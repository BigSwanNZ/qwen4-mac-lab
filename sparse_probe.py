"""Trace sparse singleton verification, replaying only on disposable caches."""

from collections import Counter
from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path
import sys

from gdn_probe import position

LENGTHS = (70, 76, 390, 1200, 2400, 395)
EVENTS = {
    "_native_indexer_scores": "native_score",
    "_portable_indexer_scores": "score",
    "_native_topk_indices": "rank",
    "_native_sparse_gqa_attention": "direct",
    "_gather_kv_rows": "gather",
    "_decode_qsa_sdpa": "decode",
    "decode_block_selection_tokens": "tokens",
}


def install():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    chain = bg._run_verify_cycle_chain
    forward = bg._call_backbone_captured
    active = ContextVar("qsa_cycle", default=None)
    frame = ContextVar("qsa_frame", default=None)
    core = None

    def attach():
        from mlx_vlm.models.qwen4_exp import language as q

        module = sys.modules[q.contiguous_causal_gathered_qsa.__module__]

        def watch(obj, method, name):
            original = getattr(obj, method)

            @wraps(original)
            def observe(*args, **kwargs):
                current = frame.get()
                if current is None:
                    return original(*args, **kwargs)
                out = original(*args, **kwargs)
                if out is not None:
                    current[name] += 1
                return out

            setattr(obj, method, observe)

        for method, name in EVENTS.items():
            watch(module, method, name)
        watch(q, "contiguous_causal_gathered_qsa", "multi")
        watch(q, "contiguous_causal_gathered_qsa_decode", "single")
        watch(q.Qwen4ExpAttention, "__call__", "layers")
        watch(q.Qwen4ExpAttention, "_fused_forward", "fused")
        watch(q.Qwen4ExpAttention, "_row_exact_masked_verify", "masked")
        watch(q.Qwen4ExpQSAIndexer, "aligned_row_mask", "aligned")
        watch(q, "decode_block_selection_mask", "selection")
        watch(q, "masked_decode_sdpa", "read")
        watch(q.q35_language, "scaled_dot_product_attention", "sdpa")
        return q, module

    @wraps(forward)
    def trace(model, inputs, cache, *args, **kwargs):
        window = active.get()
        if window is None:
            return forward(model, inputs, cache, *args, **kwargs)
        width = int(inputs.shape[1])
        row = dict(width=width, offset=position(cache))
        window["calls"].append(row)
        samples = window["samples"]
        if (
            width in (4, 8)
            and row["offset"] >= 2051
            and width not in samples
            and window["cycle"] >= 1
        ):
            from sparse_replay import replay

            if args:
                raise RuntimeError("Expected keyword verifier controls")
            row["replay"] = replay(bg, forward, *core, model, inputs, cache, kwargs)
            samples.add(width)
        counter = Counter()
        token = frame.set(counter)
        try:
            result = forward(model, inputs, cache, *args, **kwargs)
        finally:
            frame.reset(token)
        row["path"] = dict(counter)
        return result

    @wraps(chain)
    def cycle(batch, state, *args, **kwargs):
        nonlocal core
        if not Path("sparse-on").is_file():
            return chain(batch, state, *args, **kwargs)
        if core is None:
            core = attach()
        if (
            len(batch.tokens) != 1
            or kwargs.get("defer_commit")
            or kwargs.get("verify_result") is not None
        ):
            raise RuntimeError("Singleton required")
        stats = state.stats
        prev = stats.accepts + stats.copy_accepted
        window = dict(cycle=int(stats.cycles), copy=bool(state.copy_drafts), calls=[])
        if not hasattr(stats, "_sparse_captures"):
            stats._sparse_captures = set()
        window["samples"] = stats._sparse_captures
        token = active.set(window)
        try:
            result = chain(batch, state, *args, **kwargs)
        finally:
            active.reset(token)
        window["accepted"] = int(stats.accepts + stats.copy_accepted - prev)
        if window["cycle"] == 0 and Path("sparse-on").read_text() == "sparseedge":
            window["stress"] = stress(*core)
        window.pop("samples")
        window["end"] = position(batch.prompt_cache)
        with open("sparse-log", "a") as out:
            print(json.dumps(window), file=out)
        return result

    bg._call_backbone_captured = trace
    bg._run_verify_cycle_chain = cycle


STRESS_STARTS = (2052, 4095, 8191, 16383, 32767, 65535, 131065)


def stress(q, core):
    """All ties and repeated cutoff values at row and launch boundaries."""
    import mlx.core as mx
    from sparse_kernels import checked, FAST, packed_mask
    from time import perf_counter_ns as clock

    checked(core, FAST)
    results = []
    for first in STRESS_STARTS:
        for w in (4, 8):
            end = first + w - 1
            placeholder = mx.zeros((1, 2, end, 1), dtype=mx.bfloat16)
            for pattern in ("tied", "steps"):
                bank = []
                expected = []
                for n in range(first, end + 1):
                    blocks = n // 4
                    if pattern == "tied":
                        score = mx.zeros((1, 4, 1, blocks), dtype=mx.float32)
                    else:
                        score = (
                            ((mx.arange(4 * blocks) * 13 + n) % 37 - 11)
                            .astype(mx.float32)
                            .reshape(1, 4, 1, blocks)
                        )
                    mask = q.decode_block_selection_mask(
                        score,
                        head_dim=128,
                        key_tokens=n,
                        compress_ratio=4,
                        block_topk=512,
                    )
                    if mask is None:
                        raise RuntimeError("Missing reference selection")
                    bank.append(score)
                    expected.append(mx.pad(mask, [(0, 0)] * 3 + [(0, end - n)]))
                ref = mx.concatenate(expected, axis=0)
                mx.eval(bank, ref, placeholder)
                times = []
                for _ in range(3):
                    mx.synchronize()
                    start = clock()
                    result = packed_mask(core, bank, placeholder)
                    mx.eval(result)
                    mx.synchronize()
                    times.append(clock() - start)
                    if not mx.array_equal(ref, result).item():
                        raise RuntimeError("Tie or causal mask mismatch")
                results.append([first, w, pattern, w, times])
    return results
