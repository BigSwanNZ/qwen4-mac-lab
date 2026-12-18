"""Use the previous target scores to shortlist Q8 draft rows in an isolated worker."""

from contextvars import ContextVar
from functools import cache, wraps
from pathlib import Path
import json

from draft_head import VOCAB, supports
from hc_path import allow

WIDTH = 8
STRIDE = VOCAB // WIDTH
KEPT = 2
SIZE = STRIDE * KEPT


def selector(scores):
    if len(scores) != WIDTH:
        raise ValueError("Invalid bucket")
    return sorted(range(WIDTH), key=lambda j: (-scores[j], j))[:KEPT]


CHOOSE = r"""
    const uint pos=thread_position_in_grid.x;
    if (pos>=B) return;
    float a=-INFINITY,b=-INFINITY;
    uint left=0,right=1;
    for (uint i=0;i<8;++i) {
        const uint cell=i*B+pos;
        float s=float(prior[cell]);
        for (uint r=1;r<4;++r) s=max(s,float(prior[cell+r*V]));
        if(i==0 || s>a) {
            b=a; right=left;
            a=s; left=i;
        } else if(i==1 || s>b) {
            b=s; right=i;
        }
    }
    selected[pos]=left*B+pos;
    selected[pos+B]=right*B+pos;
"""

# Each SIMD group computes one selected vocabulary row. Its first sibling
# also initializes the six rejected slots. Neither group writes the other's
# result. Keep the installed Q8 packing, dot arithmetic and reduction order.
SCORE = r"""
    const uint lane=thread_index_in_simdgroup;
    const uint i=thread_position_in_grid.y;
    const uint row=ids[i];
    if(i<B && lane<8){
        const uint token=lane*B+i;
        if(token!=row && token!=ids[B+i]) logits[token]=T(-INFINITY);
    }
    row_exact_tile<T,2048,1,1,1>(x, weights+row*512, scales+row*32,
        offsets+row*32, logits+row, 0, 0, 0, lane);
"""


@cache
def kernels():
    import mlx.core as mx
    from omlx.patches import row_exact_qmv

    return (
        mx.fast.metal_kernel(
            name="lab_choose_bands",
            input_names=["prior"],
            output_names=["selected"],
            source=CHOOSE,
        ),
        mx.fast.metal_kernel(
            name="lab_score_bands",
            input_names=["x", "weights", "scales", "offsets", "ids"],
            output_names=["logits"],
            source=SCORE,
            header=row_exact_qmv._header(8, 64, True, True),
        ),
    )


def candidates(mx, prior, proof):
    if prior.shape != (4, VOCAB) or prior.dtype not in (mx.bfloat16, mx.float32):
        raise RuntimeError("Unexpected target score layout")
    ids = kernels()[0](
        inputs=[prior],
        template=[("B", STRIDE), ("V", VOCAB)],
        grid=(STRIDE, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(SIZE,)],
        output_dtypes=[mx.uint32],
    )[0]
    if proof:
        scores = mx.max(prior, axis=0).reshape(WIDTH, STRIDE)
        order = mx.argsort(-scores.astype(mx.float32), axis=0)[:KEPT].astype(mx.uint32)
        expected = order * STRIDE + mx.arange(STRIDE, dtype=mx.uint32)[None, :]
        if not mx.array_equal(expected.reshape(-1), ids).item():
            raise RuntimeError("Changed bucket winners")
    return ids


def score(mx, head, x, ids):
    if x.size != 2048 or x.shape[-1] != 2048 or x.dtype != mx.bfloat16:
        raise RuntimeError("Only singleton BF16 proposals are supported")
    return kernels()[1](
        inputs=[x, head.weight, head.scales, head.biases, ids],
        template=[("T", mx.bfloat16), ("B", STRIDE)],
        grid=(32, SIZE, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(*x.shape[:-1], VOCAB)],
        output_dtypes=[mx.bfloat16],
    )[0]


def verify(mx, ids, raw, result):
    from joint_probe import equal

    ref = raw.reshape(-1)
    test = result.reshape(-1)
    match = equal(mx, ref[ids], test[ids])
    count = mx.sum(test == -float("inf"))
    full = mx.argmax(ref - mx.logsumexp(ref))
    reduced = mx.argmax(test - mx.logsumexp(test))
    valid = match & (count == VOCAB - SIZE) & mx.all(mx.isfinite(test[ids]))
    if not valid.item():
        raise RuntimeError("Changed selected logits or missing mask")
    return int((full == reduced).item())


def install(proof=False):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    original = bg._chain_next_drafts
    cycle = bg._run_verify_cycle_chain
    greedy = bg._greedy_targets
    finish = bg._log_mtp_stats
    live = ContextVar("prior_window", default=None)
    selected = ContextVar("draft_only", default=None)
    marker = Path("rank-on" if proof else "bucket-on")
    bound = None

    def bind(head):
        cls = type(head)
        old = cls.__call__
        if (
            head.weight.dtype != mx.uint32
            or head.scales.dtype != head.biases.dtype
            or head.scales.dtype != mx.bfloat16
            or head.scales.shape != head.biases.shape
            or head.scales.shape != (VOCAB, 32)
        ):
            raise RuntimeError("Unexpected Q8 vocabulary")

        @wraps(old)
        def project(layer, x):
            data = selected.get()
            if data is None or layer is not head:
                return old(layer, x)
            ids, record = data
            out = score(mx, head, x, ids)
            record["calls"] += 1
            if proof:
                actual = old(layer, x)
                record["matches"] += verify(mx, ids, actual, out)
                return actual
            return out

        cls.__call__ = project

    @wraps(cycle)
    def observe(batch, state, **kw):
        stats = state.stats
        if not hasattr(stats, "_lab_bucket"):
            stats._lab_bucket = (
                dict(active=0, skips=0, calls=0) if marker.exists() else None
            )
            if proof and stats._lab_bucket is not None:
                stats._lab_bucket["matches"] = 0
        record = stats._lab_bucket
        if record is None:
            return cycle(batch, state, **kw)
        align = int(getattr(batch.model, "_omlx_mtp_commit_align", 0) or 0)
        dist = align - len(batch.tokens[0]) % align if align else 0
        if (
            len(batch.tokens) != 1
            or state.controller is not None
            or state.head_clone
            or not allow(
                bg._is_greedy(batch), state.drafts.size, state.copy_drafts, dist
            )
            or any(
                kw.get(k) is not None
                for k in (
                    "verify_result",
                    "greedy_result",
                    "draft_jobs",
                    "commit_cache",
                )
            )
            or kw.get("defer_commit")
            or bg._live_processors(bg._proc_list(batch), 4)
        ):
            record["skips"] += 1
            return cycle(batch, state, **kw)
        token = live.set([record, None])
        before = record["active"]
        try:
            return cycle(batch, state, **kw)
        finally:
            live.reset(token)
            if record["active"] == before:
                record["skips"] += 1

    @wraps(greedy)
    def targets(scores):
        data = live.get()
        if data is not None:
            if data[1] is not None:
                raise RuntimeError("Multiple greedy targets")
            data[1] = scores
        return greedy(scores)

    @wraps(original)
    def propose(
        batch, state, hidden, committed, previous, depth=None, *, prepared_block=None
    ):
        nonlocal bound

        def run():
            return original(
                batch,
                state,
                hidden,
                committed,
                previous,
                depth,
                prepared_block=prepared_block,
            )

        data = live.get()
        # Only a detached replay supplies a third field. Live requests still
        # require exactly three proposals and four preceding target rows.
        allowed = data[2] if data is not None and len(data) == 3 else 3
        if (
            data is None
            or data[1] is None
            or prepared_block is not None
            or (state.depth if depth is None else depth) != allowed
            or allowed not in (1, 2, 3)
            or state.copy_drafts
            or state.boundary_emit_pending
        ):
            return run()
        record, prior = data[:2]
        lang = bg._mtp_language_model(batch.model)
        head = lang.lm_head
        if bound is None:
            if (
                not supports(head, bg._mtp_module(lang), 3, True, False)
                or bg._cluster_mtp(batch.model) is not None
            ):
                raise RuntimeError("Unsupported proposal model")
            bind(head)
            bound = head
        if head is not bound:
            raise RuntimeError("Head changed")
        ids = candidates(mx, prior, proof)
        before = record["calls"]
        token = selected.set((ids, record))
        try:
            result = run()
        finally:
            selected.reset(token)
        if record["calls"] != before + allowed:
            raise RuntimeError("Unexpected number of draft calls")
        record["active"] += 1
        return result

    @wraps(finish)
    def flush(uid, stats, reason):
        record = getattr(stats, "_lab_bucket", None)
        if record is not None:
            if record["active"] + record["skips"] != stats.cycles:
                raise RuntimeError("Incomplete cycle count")
            Path("bucket-results").write_text(json.dumps(record))
        return finish(uid, stats, reason)

    bg._greedy_targets = targets
    bg._chain_next_drafts = propose
    bg._run_verify_cycle_chain = observe
    bg._log_mtp_stats = flush
    return live
