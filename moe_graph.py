"""Trial a compiled four-row routed MoE in a single pinned worker."""

from contextvars import ContextVar
from functools import wraps


def install(proof=False):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    import mlx.core as mx

    verify = bg._run_verify_cycle_chain
    active = ContextVar("moe", default=None)
    graphs = {}

    def patch():
        from omlx.patches import qwen35_moe_routed_decode as m

        routed = m.routed_verify_window

        @wraps(routed)
        def call(layer, x):
            state = active.get()
            if (
                state is None
                or x.shape != (1, 4, 2048)
                or not m._WINDOW_PROVEN
                or m._WINDOW_DISABLED
                or m._DISABLED
            ):
                return routed(layer, x)
            key = id(layer), x.dtype
            if key not in graphs:
                orig = routed(layer, x)
                if orig is None:
                    return orig
                graph = mx.compile(lambda inp: routed(layer, inp))
                y = graph(x)
                if (
                    y is None
                    or y.dtype != orig.dtype
                    or not mx.array_equal(orig, y).item()
                ):
                    raise RuntimeError("MoE graph failed first-use parity")
                graphs[key] = graph
            else:
                y = graphs[key](x)
            if proof and hasattr(state, "_q4_tile_probe"):
                state._q4_tile_probe.append(4)
            if not getattr(state, "_lab_graph", False):
                state._lab_graph = True
                print("LAB_MOE_COMPILED", flush=True)
            return y

        m.routed_verify_window = call

    initialized = False

    @wraps(verify)
    def run(gen, state, *args, **kwargs):
        nonlocal initialized
        if not initialized:
            patch()
            initialized = True
        token = active.set(state)
        try:
            return verify(gen, state, *args, **kwargs)
        finally:
            active.reset(token)

    bg._run_verify_cycle_chain = run
    if proof:
        from tile_proof import install_probe

        install_probe(active, bg, mx)


def check_graph(probes):
    if not probes or len(set(r["cycle"] for r in probes)) != len(probes):
        raise ValueError("Missing or duplicate MoE replay cycle")
    for row in probes:
        if (
            row["hits"] != 40
            or row["max_key"] != 4
            or row["arrays"] < 3
            or row["equal"] is not True
        ):
            raise ValueError("Unverified compiled MoE")
