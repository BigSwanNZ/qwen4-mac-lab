"""Isolate the two-input Q6 gate/up kernel in a pinned local verifier worker."""

from contextvars import ContextVar
from functools import wraps

from expert_reuse import Layer

MODE = "pair-bound"


def rollback(bg, mx, model, source, left, right, results, cycle):
    """Exercise the same partial acceptance on both disposable verifier caches."""
    from tile_proof import same_tree

    def offsets(items):
        return [
            (int(c.offset), int(c._index_offset))
            for c in items
            if hasattr(c, "_index_offset")
        ]

    base = offsets(source)
    if len(base) != 10 or any(a != b for a, b in base):
        raise RuntimeError("Unknown sparse cache layout")
    accepted = cycle % 4
    for cache, result in zip((left, right), results):
        if offsets(cache) != [(a + 4, b + 4) for a, b in base]:
            raise RuntimeError("Unexpected four-row cache position")
        if not bg._chain_rollback(model, cache, accepted, 3, result[2]):
            raise RuntimeError("Cannot restore accepted prefix")
        if offsets(cache) != [(a + accepted + 1, b + accepted + 1) for a, b in base]:
            raise RuntimeError("Rollback position mismatch")
    checks = []
    if (
        not same_tree(mx, [c.state for c in left], [c.state for c in right], checks)
        or len(checks) < 40
        or not mx.all(mx.stack(checks)).item()
    ):
        raise RuntimeError("Different post-rollback state")
    return dict(accepted=accepted, rollback_arrays=len(checks), offset_pairs=len(base))


def install(proof=False):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    active = ContextVar("q4_expert_pairs", default=None)
    ordinary = bg._run_verify_cycle_chain
    installed = False
    layers = {}

    def patch():
        from omlx.patches import qwen35_moe_routed_decode as m

        window = m.routed_window
        verify = m.routed_verify_window

        @wraps(verify)
        def bind(block, x):
            if x.shape == (1, 4, 2048) and active.get() is not None:
                plan = m.cached_per_module(
                    block, "_omlx_routed_decode_plan", m._build_plan, depth=2
                )
                if id(plan) not in layers:
                    layer = Layer(block, plan)
                    layer.verify_bindings()
                    layers[id(plan)] = layer
                if len(layers) == 40:
                    m.routed_verify_window = verify
            return verify(block, x)

        @wraps(window)
        def launch(plan, x, indices, scores):
            state = active.get()
            if state is None or x.shape != (4, 2048):
                return window(plan, x, indices, scores)
            if proof and not hasattr(state, "_q4_tile_probe"):
                return window(plan, x, indices, scores)
            h = layers[id(plan)].gate(x, indices, MODE)
            out = m._window_down(plan, h, indices, scores)
            if proof:
                state._q4_tile_probe.append(4)
            else:
                state._lab_pair_hits += 1
            return out

        m.routed_verify_window = bind
        m.routed_window = launch

    @wraps(ordinary)
    def cycle(batch, state, *args, **kwargs):
        nonlocal installed
        if not installed:
            patch()
            installed = True
        if len(batch.tokens) != 1 or int(state.drafts.size) != 3:
            return ordinary(batch, state, *args, **kwargs)
        token = active.set(state)
        state._lab_pair_hits = 0
        try:
            result = ordinary(batch, state, *args, **kwargs)
            if not proof:
                if state._lab_pair_hits != 40:
                    raise RuntimeError("Missing grouped dispatch")
                if not getattr(state, "_lab_pair_seen", False):
                    print("LAB_EXPERT_KERNEL=" + MODE, flush=True)
                    state._lab_pair_seen = True
            return result
        finally:
            active.reset(token)

    bg._run_verify_cycle_chain = cycle
    if proof:
        from tile_proof import install_probe

        install_probe(active, bg, mx, extra=rollback)


def check(probes):
    if not probes or len(set(r["cycle"] for r in probes)) != len(probes):
        raise ValueError("Missing or duplicate verifier snapshot")
    if {r["accepted"] for r in probes} != set(range(4)):
        raise ValueError("Incomplete rollback coverage")
    for r in probes:
        if (
            r["equal"] is not True
            or r["hits"] != 40
            or r["max_key"] != 4
            or r["arrays"] != 104
            or r["cycle"] % 7 != 2
            or r["accepted"] != r["cycle"] % 4
            or r["offset_pairs"] != 10
            or r["rollback_arrays"] != r["arrays"] - 2
        ):
            raise ValueError("Invalid partial rollback evidence")
