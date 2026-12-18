"""Shortlist only the speculative proposer. The full verifier owns all output.

Scope: a disposable single-request Qwen4 oQ6e worker. Never replace lm_head
or change the target vocabulary. Indices are contiguous runs of tokenizer
ranks (general text, CJK and the tail), independent of benchmark answers.
"""

from functools import wraps

VOCAB = 248320
RANGES = {
    "compact": ((0, 32768), (95232, 119808), (247808, VOCAB)),
    "wide": ((0, 65536), (95232, 137216), (247808, VOCAB)),
    "full": ((0, VOCAB),),
}


def supports(head, mtp, depth, greedy, processed):
    return (
        greedy
        and not processed
        and depth in (1, 2, 3)
        and type(mtp).__name__ == "Qwen4ExpMTPModule"
        and getattr(head, "bits", None) == 8
        and getattr(head, "group_size", None) == 64
        and getattr(head, "mode", None) == "affine"
        and getattr(getattr(head, "weight", None), "shape", ()) == (VOCAB, 512)
        and "bias" not in head
    )


def pack(mx, head, preset):
    spans = RANGES[preset]
    ids = mx.concatenate(
        [mx.arange(start, end, dtype=mx.uint32) for start, end in spans]
    )
    operands = tuple(
        mx.concatenate([a[start:end] for start, end in spans], axis=0)
        for a in (head.weight, head.scales, head.biases)
    )
    mx.eval(ids, *operands)
    return ids, operands


def install(preset):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    original = bg._chain_next_drafts
    cached = None

    @wraps(original)
    def propose(g, s, hidden, committed, previous, depth=None, *, prepared_block=None):
        nonlocal cached

        def stock():
            return original(
                g, s, hidden, committed, previous, depth, prepared_block=prepared_block
            )

        if (
            s.controller is not None
            or prepared_block is not None
            or not bg._is_greedy(g)
        ):
            return stock()
        width = s.depth if depth is None else depth
        if not width or len(g.tokens) != 1 or bg._cluster_mtp(g.model) is not None:
            return stock()
        lang = bg._mtp_language_model(g.model)
        mtp = bg._mtp_module(lang)
        head = getattr(lang, "lm_head", None)
        if not supports(
            head, mtp, width, True, bg._live_processors(bg._proc_list(g), width)
        ):
            if not getattr(s, "_lab_reported", False):
                s._lab_reported = True
                print(
                    "LAB_UNSUPPORTED",
                    type(mtp).__name__,
                    type(head).__name__,
                    getattr(getattr(head, "weight", None), "shape", ()),
                    flush=True,
                )
            return stock()
        if cached is None or cached[0] is not head:
            cached = (head, *pack(mx, head, preset))
        _, ids, operands = cached
        if not getattr(s, "_lab_shortlist", False):
            print("LAB_DRAFT_HEAD=" + preset, flush=True)
            s._lab_shortlist = True

        # The first call folds every committed token into the persistent cache.
        # Further speculative calls follow oMLX's clone or trim protocol.
        history = s.mtp_cache
        hidden = bg._head_input(g.model, hidden)
        tokens = committed.reshape(1, -1)
        proposals = []
        for j in range(width):
            features, residual = mtp(hidden, tokens, lang.model.embed_tokens, history)
            scores = mx.quantized_matmul(
                features[:, -1, :], *operands, transpose=True, group_size=64, bits=8
            )
            chosen = mx.take(ids, mx.argmax(scores, axis=-1))
            proposals.append(chosen)
            if j == 0:
                s.hist_offset += int(committed.size)
                if width > 1:
                    history = (
                        bg._clone_mtp_head_cache(history)
                        if s.head_clone
                        else bg._chain_tail_caches(g.model, history) or history
                    )
            if j + 1 < width:
                hidden = residual[:, -1:]
                tokens = chosen.reshape(1, 1)
                mx.async_eval(chosen, hidden)
        s.drafts = mx.concatenate(proposals)
        s.draft_lps, s.draft_accept_lps = [], []
        mx.async_eval(s.drafts)

    bg._chain_next_drafts = propose
