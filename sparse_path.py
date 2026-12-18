"""Grouped masked verification, restricted to guarded greedy lab suites."""

from contextvars import ContextVar
from functools import wraps
import json
import sys

from sparse_kernels import adapt, packed_attention, packed_mask
from sparse_replay import score


def eligible(rows, first, heads, planner):
    if (
        rows not in (4, 8)
        or first < 2052
        or first + rows - 1 > 131072
        or heads not in (16, 24)
    ):
        return False
    start = planner(heads // 2, first)
    return start is not None and start == planner(heads // 2, first + rows - 1)


def install():
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    chain = bg._run_verify_cycle_chain
    finish = bg._log_mtp_stats
    active = ContextVar("sparse_group", default=None)
    installed = False

    def patch():
        from mlx_vlm.models.qwen4_exp import language as q

        core = sys.modules[q.masked_decode_sdpa.__module__]
        cls = q.Qwen4ExpAttention
        original = cls._row_exact_masked_verify

        def launch(indexer, iq, bank, query, key, value, scale):
            w = query.shape[2]
            first = key.shape[2] - w + 1
            if (
                iq.shape != (1, 4, w, 128)
                or bank.dtype != mx.float32
                or indexer.compress_ratio != 4
                or indexer.block_topk != 512
            ):
                raise RuntimeError("Unverified sparse geometry")
            scores = score(mx, iq, bank, first, w)
            mask = packed_mask(core, scores, key)
            out = packed_attention(core, query, key, value, mask, scale, False)
            active.get()[str(w)] += 1
            return [out]

        grouped = adapt(q, core, launch)

        @wraps(original)
        def route(layer, x, cache, positions):
            if (
                active.get() is not None
                and eligible(
                    x.shape[1],
                    cache.offset + 1,
                    layer.num_attention_heads,
                    core._two_pass_blocks,
                )
                and len(core._DECODE_SDPA_KERNELS) == 2
                and 128 in core._DECODE_SELECT_DIVISORS
                and layer.scale in core._DECODE_SDPA_SCALES
            ):
                return grouped(layer, x, cache, positions)
            return original(layer, x, cache, positions)

        cls._row_exact_masked_verify = route

    @wraps(chain)
    def cycle(batch, state, *args, **kwargs):
        nonlocal installed
        if not installed:
            patch()
            installed = True
        stats = state.stats
        if not hasattr(stats, "_lab_group"):
            stats._lab_group = {"4": 0, "8": 0}
        if (
            len(batch.tokens) != 1
            or not bg._is_greedy(batch)
            or stats.cycles == 0
            or kwargs.get("verify_result") is not None
            or kwargs.get("defer_commit")
        ):
            return chain(batch, state, *args, **kwargs)
        marker = active.set(stats._lab_group)
        try:
            return chain(batch, state, *args, **kwargs)
        finally:
            active.reset(marker)

    @wraps(finish)
    def flush(uid, stats, reason):
        print(
            "LAB_QSA_GROUP="
            + json.dumps(getattr(stats, "_lab_group", {"4": 0, "8": 0})),
            flush=True,
        )
        return finish(uid, stats, reason)

    bg._run_verify_cycle_chain = cycle
    bg._log_mtp_stats = flush
