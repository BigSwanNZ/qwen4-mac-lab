"""Read-only prefill observations in an isolated, warmed Qwen4 worker."""

from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path
import random
import sys
import time


def measure(mx, fn):
    mx.synchronize()
    t0 = time.perf_counter_ns()
    value = fn()
    if value is None:
        raise RuntimeError("Expected the native QSA path")
    mx.eval(value)
    return value, round((time.perf_counter_ns() - t0) / 1e6, 6)


def replay(mx, tensors, offset, stock):
    """Compare native dispatches on one live set of K/V and selected blocks."""
    from omlx.custom_kernels.attention import fast

    query, keys, values, blocks = tensors
    ids = mx.contiguous(blocks.astype(mx.uint32)[:, None])
    mx.eval(query, keys, values, ids, stock)
    variants = [(64, 64), (128, 32), (64, 32)]
    results = []
    rng = random.Random(offset)
    for rep in range(-1, 4):
        rng.shuffle(variants)
        for k, d in variants:

            def trial():
                return fast.sparse_gqa_attention(
                    query,
                    keys,
                    values,
                    ids,
                    query.shape[-1] ** -0.5,
                    offset,
                    key_tile=k,
                    dimension_tile=d,
                ).transpose(0, 2, 1, 3)

            try:
                out, ms = measure(mx, trial)
            except (RuntimeError, ValueError):
                if (k, d) == (64, 64):
                    raise
                if rep >= 0:
                    results.append([k, d, rep, None, False])
                continue
            same = out.dtype == stock.dtype and bool(mx.array_equal(out, stock).item())
            if (k, d) == (64, 64) and not same:
                raise RuntimeError("Stock attention replay changed")
            if rep >= 0:
                results.append([k, d, rep, ms, same])
    return results


def install():
    # Wait until registration has selected the app's compatibility model.
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    original = bg._run_verify_cycle_chain

    @wraps(original)
    def start(*args, **kwargs):
        bg._run_verify_cycle_chain = original
        instrument()
        return original(*args, **kwargs)

    bg._run_verify_cycle_chain = start


def instrument():
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language as q

    core = sys.modules[q.contiguous_causal_gathered_qsa.__module__]
    attention = q.Qwen4ExpAttention.__call__
    active = ContextVar("prefill_sample", default=None)
    first = None

    def wrap(name, phase):
        fn = getattr(core, name)

        @wraps(fn)
        def record(*args, **kwargs):
            item = active.get()
            if item is None:
                return fn(*args, **kwargs)
            mx.eval(*[v for v in args if isinstance(v, mx.array)])
            result, ms = measure(mx, lambda: fn(*args, **kwargs))
            rows = args[0].shape[2 if phase == "attend" else 1]
            sample = dict(phase=phase, rows=rows, ms=ms)
            if phase == "attend":
                offset = kwargs["q_offset"]
                sample["offset"] = offset
                if (
                    item["before"] >= 4096
                    and item["before"] <= 8192
                    and not any("tiles" in s for s in item["ops"])
                ):
                    sample["tiles"] = replay(mx, args, offset, result)
            item["ops"].append(sample)
            return result

        setattr(core, name, record)

    wrap("_native_indexer_scores", "scores")
    wrap("_native_topk_indices", "select")
    wrap("_native_sparse_gqa_attention", "attend")

    @wraps(attention)
    def sample(layer, x, *args, **kwargs):
        nonlocal first
        cache = kwargs.get("cache", args[1] if len(args) >= 2 else None)
        if x.shape[1] <= 16 or not Path("prefill-on").exists():
            return attention(layer, x, *args, **kwargs)
        if first is None:
            first = layer
        if first is not layer:
            return attention(layer, x, *args, **kwargs)
        item = dict(
            before=cache.offset, idx_before=cache._index_offset, rows=x.shape[1], ops=[]
        )
        token = active.set(item)
        try:
            result = attention(layer, x, *args, **kwargs)
        finally:
            active.reset(token)
        item.update(after=cache.offset, idx_after=cache._index_offset)
        with open("prefill-log", "a") as f:
            print(json.dumps(item, allow_nan=False), file=f)
        return result

    q.Qwen4ExpAttention.__call__ = sample
