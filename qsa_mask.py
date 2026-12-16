"""Exact dense-prefix attention masks for a single Qwen4 verifier worker.

The existing indexer still computes the selection object and updates its cache.
Below the sparse threshold the boolean mask is determined only by query ends.
The shortcut avoids consuming the lazy top-k and token-scatter graph.
"""

from contextvars import ContextVar
from functools import wraps


def eligible(selection, ratio, budget):
    if ratio != 4 or budget != 512 or not selection.zero_padding:
        return False
    size = selection.key_len
    shape = selection.query_ends.shape
    return (
        type(size) is int
        and len(shape) == 2
        and shape[0] == 1
        and shape[1] in (3, 4)
        and shape[1] <= size < (budget + 1) * ratio
    )


def make_kernel(mx):
    return mx.fast.metal_kernel(
        name="q4_verifier_causal_mask",
        input_names=["ends"],
        output_names=["visible"],
        source="""
            uint col = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            visible[row * threads_per_grid.x + col] = int(col) < ends[row];
        """,
    )


def causal(mx, kernel, ends, length):
    rows = ends.shape[1]
    return kernel(
        inputs=[ends.astype(mx.int32)],
        grid=(length, rows, 1),
        threadgroup=(min(length, 128), 1, 1),
        output_shapes=[(1, 1, rows, length)],
        output_dtypes=[mx.bool_],
    )[0]


def install(proof=False):
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpQSAIndexer
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    if not mx.metal.is_available():
        raise RuntimeError("The verifier mask requires Metal")
    base = Qwen4ExpQSAIndexer.build_mask
    if getattr(base, "_q4_mask", False):
        return
    kernel = make_kernel(mx)
    active = ContextVar("qwen4_mask_state", default=None)
    verify = bg._run_verify_cycle_chain

    @wraps(verify)
    def observe(generator, state, *args, **kwargs):
        token = active.set(state)
        try:
            return verify(generator, state, *args, **kwargs)
        finally:
            active.reset(token)

    @wraps(base)
    def build(indexer, selection):
        state = active.get()
        if state is None or not eligible(
            selection, indexer.compress_ratio, indexer.block_topk
        ):
            return base(indexer, selection)
        if proof and hasattr(state, "_q4_mask_probe"):
            state._q4_mask_probe.append(selection.key_len)
        if not getattr(state, "_q4_mask_seen", False):
            state._q4_mask_seen = True
            print("Q4_LAB_MASK_ACTIVE=metal", flush=True)
        return causal(mx, kernel, selection.query_ends, selection.key_len)

    build._q4_mask = True
    Qwen4ExpQSAIndexer.build_mask = build
    bg._run_verify_cycle_chain = observe
    if proof:
        from mask_proof import install_probe

        install_probe(active, bg, mx)


def validate():
    """Compare directly to the installed indexer's ordinary boolean mask."""
    from types import SimpleNamespace

    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpQSAIndexer

    kernel = make_kernel(mx)
    cases = []
    for length in (
        3,
        4,
        5,
        7,
        8,
        31,
        32,
        33,
        63,
        64,
        65,
        127,
        128,
        129,
        255,
        256,
        257,
        511,
        512,
        513,
        1023,
        1024,
        1025,
        2047,
        2048,
        2049,
        2050,
        2051,
    ):
        for rows in (3, 4):
            if rows > length:
                continue
            ends = mx.arange(length - rows + 1, length + 1, dtype=mx.int32)[None]
            ids = mx.arange(512, dtype=mx.int32)[None, None, :]
            selection = SimpleNamespace(
                key_len=length,
                zero_padding=True,
                query_ends=ends,
                complete_counts=ends // 4,
                left_padding=mx.zeros((1,), dtype=mx.int32),
                selected_blocks=mx.where(ids < (ends // 4)[..., None], ids, -1),
            )
            if not eligible(selection, 4, 512):
                raise RuntimeError("Guard excluded a test case")
            ref = Qwen4ExpQSAIndexer.build_mask(
                SimpleNamespace(compress_ratio=4, block_topk=512), selection
            )
            test = causal(mx, kernel, ends, length)
            if (
                test.dtype != ref.dtype
                or test.shape != ref.shape
                or not mx.array_equal(test, ref).item()
            ):
                raise ValueError(f"Mask mismatch at {length=} {rows=}")
            cases.append((length, rows))
    return dict(shapes=len(cases), elements=sum(n * m for n, m in cases), exact=True)


if __name__ == "__main__":
    import json

    print(json.dumps(validate()))
