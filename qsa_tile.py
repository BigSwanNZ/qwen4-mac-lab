"""Guarded Metal launch-geometry experiment on the oMLX compatibility path."""

from contextvars import ContextVar
from functools import wraps


def install(proof=False):
    # Loading the VLM package before oMLX has registered Qwen4 vision support
    # can bind an incompatible vision class. Wait until model loading is done.
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    original = bg._run_verify_cycle_chain

    @wraps(original)
    def first_cycle(*args, **kwargs):
        bg._run_verify_cycle_chain = original
        _install_loaded(proof)
        return bg._run_verify_cycle_chain(*args, **kwargs)

    bg._run_verify_cycle_chain = first_cycle


def eligible(rows, end, ratio, budget):
    return (
        type(end) is int
        and rows in (3, 4)
        and ratio == 4
        and budget == 512
        and rows <= end < (budget + 1) * ratio
    )


def _install_loaded(proof):
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language as q
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    if not mx.metal.is_available():
        raise RuntimeError("Metal required")
    verify = bg._run_verify_cycle_chain
    dense = q.Qwen4ExpAttention._fused_forward
    active = ContextVar("verifier", default=None)
    window = ContextVar("dense", default=None)
    qmv = q.row_exact_qmv
    launch = qmv.quantized_linears_tiled

    @wraps(verify)
    def observe(generator, state, *args, **kwargs):
        token = active.set(state)
        try:
            return verify(generator, state, *args, **kwargs)
        finally:
            active.reset(token)

    @wraps(dense)
    def scope(layer, x, cache, position_ids):
        state = active.get()
        if state is None:
            return dense(layer, x, cache, position_ids)
        rows = x.shape[1]
        end = cache._index_offset + rows
        if not eligible(
            rows, end, layer.indexer.compress_ratio, layer.indexer.block_topk
        ):
            return dense(layer, x, cache, position_ids)
        token = window.set((state, end))
        try:
            return dense(layer, x, cache, position_ids)
        finally:
            window.reset(token)

    @wraps(launch)
    def tuned(linears, x, rows_per_group, rps, unrolled=False):
        current = window.get()
        if current is not None and rps == 4 and unrolled and len(linears) in (1, 4):
            result = launch(linears, x, rows_per_group, 2, unrolled)
            if result is not None:
                state, end = current
                if proof and hasattr(state, "_q4_tile_probe"):
                    state._q4_tile_probe.append(end)
                if not getattr(state, "_q4_tile_seen", False):
                    state._q4_tile_seen = True
                    print("Q4_LAB_TILE_ACTIVE=metal", flush=True)
                return result
        return launch(linears, x, rows_per_group, rps, unrolled)

    qmv.quantized_linears_tiled = tuned
    q.Qwen4ExpAttention._fused_forward = scope
    bg._run_verify_cycle_chain = observe
    if proof:
        from tile_proof import install_probe

        install_probe(active, bg, mx)
