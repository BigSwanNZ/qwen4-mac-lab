"""Estimate proposal coverage from the previous verification, without steering it."""

from collections import Counter
from draft_head import RANGES, VOCAB

WIDTHS = (4, 8, 16, 32, 64, 128)
KEEP = (1, 2, 4)
MODES = tuple((w, k) for w in WIDTHS for k in KEEP if k < w)
LABELS = ("compact", "wide", *(f"{w}x{k}" for w, k in MODES))


def first_miss(flags):
    return next((i for i, v in enumerate(flags) if not v), 3)


def observe(bg, stats, state, batch, copied):
    import mlx.core as mx

    prior = getattr(stats, "_band_prior", None)
    stats._band_prior = None
    if copied:
        return {"skip": "copy"}
    if prior is None:
        return {"skip": "prior"}
    align = int(getattr(batch.model, "_omlx_mtp_commit_align", 0) or 0)
    dist = align - len(batch.tokens[0]) % align if align else 0
    if state.boundary_emit_pending or 0 < dist <= 4:
        return {"skip": "boundary"}
    if (
        state.drafts.shape != (3,)
        or len(state.draft_lps) != 3
        or bg._live_processors(bg._proc_list(batch), 4)
    ):
        raise RuntimeError("Unsupported proposal state")
    # Only compare the three relevant buckets. Match the order of the
    # device selector. Smaller token ID wins when scores tie.
    ids = state.drafts.astype(mx.int32)
    selected = mx.max(prior[:, ids], axis=0)
    ranks = []
    for width in WIDTHS:
        stride = VOCAB // width
        buckets = ids[:, None] % stride + mx.arange(width)[None, :] * stride
        values = mx.max(prior[:, buckets], axis=0)
        better = (values > selected[:, None]) | (
            (values == selected[:, None]) & (buckets < ids[:, None])
        )
        ranks.append(mx.sum(better, axis=1))
    actual = mx.argmax(mx.stack(state.draft_lps), axis=1)
    if not mx.array_equal(ids, actual).item():
        raise RuntimeError("Unexpected greedy draft")
    counts = mx.stack(ranks).tolist()
    winners = []
    for name in ("compact", "wide"):
        winners.append([any(a <= i < b for a, b in RANGES[name]) for i in ids.tolist()])
    for width, rank in zip(WIDTHS, counts, strict=True):
        if any(x < 0 or x >= width for x in rank):
            raise RuntimeError("Invalid bucket rank")
        winners.extend([[x < k for x in rank] for k in KEEP if k < width])
    return {"coverage": [first_miss(v) for v in winners]}


def summarize(windows):
    hist = [[[0] * 4 for _ in range(4)] for _ in LABELS]
    skips = Counter()
    for (_, copied, _, accepted, _), d in windows:
        if "skip" in d:
            skips[d["skip"]] += 1
        else:
            if copied or not 0 <= accepted <= 3:
                raise RuntimeError("Invalid stored acceptance")
            for cells, retained in zip(hist, d["coverage"], strict=True):
                cells[accepted][retained] += 1
    return dict(skips=dict(skips), hist=hist)
