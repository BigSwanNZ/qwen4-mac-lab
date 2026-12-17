"""Price deeper proposals on detached histories after actual full accepts."""

from copy import copy
from functools import wraps
from time import perf_counter_ns as clock

from branch_replay import forward, prefix, rollback
from bulk_probe import compare
from gdn_probe import position, snapshot
from replay_cache import copy_cache


def watch(bg, active):
    draft = bg._chain_next_drafts

    @wraps(draft)
    def fold(batch, state, hidden, committed, prev, *a, **kw):
        # During the real call the prior speculative tail has already been
        # trimmed. Keep only a four-token committed fold in the normal path.
        if active.get() is not None:
            state._deep_input = None
            if (
                committed.size == 4
                and kw.get("depth") is None
                and kw.get("prepared_block") is None
                and not state.boundary_emit_pending
                and not state.head_clone
                and not bg._live_processors(bg._proc_list(batch), 7)
                and all(c.offset == state.hist_offset for c in state.mtp_cache)
            ):
                state._deep_input = (
                    hidden,
                    committed,
                    state.hist_offset,
                    copy_cache(state.mtp_cache),
                )
        return draft(batch, state, hidden, committed, prev, *a, **kw)

    bg._chain_next_drafts = fold


def streak(windows):
    n = 0
    for (anchor, copied, ids, m, emitted), _ in reversed(windows):
        if copied or m != 3 or len(ids) != 3 or len(emitted) != 4:
            break
        n += 1
    return n


def measure(bg, batch, state, windows, *, reverse=False):
    n = streak(windows)
    if not n:
        return {}
    if state.copy_drafts:
        return dict(skip="copy")
    record = getattr(state, "_deep_input", None)
    align = int(getattr(batch.model, "_omlx_mtp_commit_align", 0) or 0)
    distance = align - len(batch.tokens[0]) % align if align else None
    if record is None or (distance is not None and distance <= 11):
        return dict(skip="boundary")
    if (
        state.drafts.size != 3
        or state.head_clone
        or bg._live_processors(bg._proc_list(batch), 7)
    ):
        raise RuntimeError("Unexpected draft geometry")
    import mlx.core as mx

    hidden, committed, hist, head_cache = record
    if hist + 4 != state.hist_offset or committed[-1].item() != state.next_main.item():
        raise RuntimeError("Invalid prior head fold")
    model = batch.model
    source = batch.prompt_cache
    base = position(source)
    head_off = [(c.offset, c._index_offset) for c in state.mtp_cache]
    first_order = 3 if sum("times" in d for _, d in windows) % 2 == 0 else 6

    if reverse:
        first_order = 9 - first_order

    def trial(depth, split=False):
        cache = copy_cache(source)
        s = copy(state)
        s.mtp_cache = copy_cache(head_cache)
        s.hist_offset = hist
        mx.eval(hidden, committed, [c.state for c in cache + s.mtp_cache])
        mx.synchronize()
        start = clock()
        bg._chain_next_drafts(batch, s, hidden, committed, None, depth=depth)
        ids = mx.concatenate([s.next_main, s.drafts])
        draft = [s.drafts[:3], *s.draft_lps[:3]]
        sent = clock()
        first = forward(bg, model, ids[None, :4] if split else ids[None, :], cache)
        logits, h = first[:2]
        if split:
            # An independent reference for all seven positions. The fourth
            # tail input is padding. None of its outputs is retained.
            rollback(bg, model, cache, first, base, 4, 3)
            tail = mx.concatenate([ids[4:], ids[6:7]])
            last = forward(bg, model, tail[None, :], cache)
            logits, h = (
                mx.concatenate([a, b[:, :3]], axis=1)
                for a, b in zip(first[:2], last[:2], strict=True)
            )
        predicted = bg._greedy_targets(bg._logprobs(logits[0]))
        mx.eval(predicted, h)
        tokens = predicted.tolist()
        m = prefix(ids[1:].tolist(), tokens)
        matcher = copy(batch._matchers[0])
        m = min(m, max(0, batch.max_tokens[0] - batch._num_tokens[0] - 1))
        for j, token in enumerate(tokens[: m + 1]):
            if matcher.advance(token):
                m = j
                break
        emitted = tokens[: m + 1]
        pivot = clock()
        if split and m < 4:
            # The split reference advanced too far for a short prefix.
            # Re-run just the native prefix, keeping the full logits for proof.
            cache = copy_cache(source)
            first = forward(bg, model, ids[None, :4], cache)
        bg._mtp_head_trim_to(s.mtp_cache, s.hist_offset)
        commit = predicted[: m + 1].astype(ids.dtype)
        bg._chain_next_drafts(batch, s, h[:, : m + 1], commit, None, depth=3)
        if split and m >= 4:
            rollback(bg, model, cache, last, base + 4, 4, m - 4)
        else:
            rollback(bg, model, cache, first, base, 4 if split else depth + 1, m)
        folded = clock()
        follow = mx.concatenate([commit[-1:], s.drafts])[None, :]
        second = forward(bg, model, follow, cache)
        targets = bg._greedy_targets(bg._logprobs(second[0][0]))
        mx.eval(targets, second[1])
        kept = prefix(s.drafts.tolist(), targets.tolist())
        rollback(bg, model, cache, second, base + 1 + m, 4, kept)
        mx.eval([c.state for c in cache])
        mx.synchronize()
        end = clock()
        if (
            s.hist_offset != state.hist_offset + m + 1
            or len(s.draft_lps) != 3
            or any(
                c.offset != s.hist_offset + 2 or c.offset != c._index_offset
                for c in s.mtp_cache
            )
        ):
            raise RuntimeError("Continuation position changed")
        final = snapshot(mx, cache, second) + [
            s.drafts,
            *s.draft_lps,
            *(a for c in s.mtp_cache for a in c.state),
        ]
        return dict(
            times=[sent - start, pivot - sent, folded - pivot, end - folded],
            out=emitted,
            draft=draft,
            first=[logits, h],
            final=final,
            kept=kept,
        )

    results = {d: trial(d) for d in (first_order, 9 - first_order)}
    ref = trial(6, True)
    a, b = results[3], results[6]
    expected = [state.drafts, *state.draft_lps]
    proof = compare(mx, expected * 2, a["draft"] + b["draft"])
    proof += compare(mx, a["first"], [x[:, :4] for x in b["first"]])
    proof += compare(mx, b["first"] + b["final"], ref["first"] + ref["final"])
    if (
        not all(proof)
        or len(proof) != 124
        or b["out"] != ref["out"]
        or b["kept"] != ref["kept"]
        or b["out"][: len(a["out"])] != a["out"]
    ):
        raise RuntimeError(
            f"Unverified deep chain {[i for i, x in enumerate(proof) if not x]}"
        )
    if position(source) != base or head_off != [
        (c.offset, c._index_offset) for c in state.mtp_cache
    ]:
        raise RuntimeError("Live positions changed")
    return dict(
        times=[a["times"], b["times"]],
        first=first_order,
        proof=len(proof),
        out=a["out"],
        long=b["out"],
        kept=[a["kept"], b["kept"]],
    )


def summarize(windows):
    """Discard all text, token IDs, tensors and distributions."""
    from collections import Counter

    emitted = [v for row, _ in windows for v in row[-1]]
    start = 0
    skip = Counter()
    trials = []
    lengths = []
    for i, ((_, copying, ids, m, out), detail) in enumerate(windows):
        lengths.append([int(copying), len(ids), m, len(out)])
        if "skip" in detail:
            skip[detail["skip"]] += 1
        elif detail:
            small = detail.pop("out")
            large = detail.pop("long")
            useful = large[: len(emitted) - start]
            if small != out or useful != emitted[start : start + len(useful)]:
                raise RuntimeError(
                    f"Different stream at {i}, lengths {len(small)}, {len(out)}, {len(useful)}, match {prefix(small, out)}, {prefix(useful, emitted[start:])}"
                )
            trials.append(
                dict(site=i, extra=len(useful) - len(small), raw=len(large), **detail)
            )
        start += len(out)
    return dict(skipped=dict(skip), lengths=lengths, trials=trials)
