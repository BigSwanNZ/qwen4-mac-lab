"""Guarded prefill proof and same-worker A/B for native full-width gate inputs."""

from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path

from stream_probe import Controls


def plan():
    import cold_map

    for task, expected, rep, _ in cold_map.plan():
        if rep == 0:
            yield task, expected, rep, "proof"
    for task, expected, rep, _ in cold_map.plan():
        if rep in (0, 1):
            for mode in ("stock", "tile") if rep == 0 else ("tile", "stock"):
                yield task, expected, rep, mode


def run(k, one, record):
    marker = Path(k, "gate-mode")
    path = Path(k, "gate-steps")
    proof = {}
    try:
        for task, expected, rep, mode in plan():
            path.write_text("")
            marker.write_text(mode)
            row = one(k, task, 256, rep)
            result = row["msg"].get("content") or ""
            if row["finish"] != "stop" or result.strip().splitlines() != expected:
                raise RuntimeError("Changed retrieval")
            row.update(
                ok=True,
                mode=mode,
                steps=[json.loads(s) for s in path.read_text().splitlines()],
            )
            if mode == "proof":
                proof[task[0]] = row["steps"]
            if not proof[task[0]] or any(
                step[:2] != ref[:2]
                or (step[0] == 4096 and (ref[1] <= 0 or ref[2] != 3 * ref[1]))
                for step, ref in zip(row["steps"], proof[task[0]], strict=True)
            ):
                raise RuntimeError("Unproven layer coverage")
            record("gatepair", row)
    finally:
        marker.unlink(missing_ok=True)


def install():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    original = bg._run_verify_cycle_chain

    @wraps(original)
    def start(*a, **kw):
        bg._run_verify_cycle_chain = original
        attach()
        return original(*a, **kw)

    bg._run_verify_cycle_chain = start


def attach():
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language as q
    from mlx_vlm.models.qwen3_5 import language as q35
    from omlx.patches import qwen35_gdn_prework as g
    from bulk_probe import compare

    context = ContextVar("prefill_gate_trial", default=None)
    model = q.Qwen4ExpModel.__call__
    native = g._qwen4_prefill
    marker = Path("gate-mode")

    @wraps(model)
    def outer(obj, x, *args, **kw):
        if x is None or x.shape[1] < 1024 or not marker.exists():
            return model(obj, x, *args, **kw)
        mode = marker.read_text()
        if context.get() is not None or mode not in ("stock", "tile", "proof"):
            raise RuntimeError("Unexpected prefill mode")
        layers = {
            id(layer.linear_attn)
            for layer in obj.layers
            if getattr(layer, "linear_attn", None) is not None
        }
        if len(layers) != 30:
            raise RuntimeError("Unexpected layer count")
        info = [x.shape[1], 0, 0]
        key = context.set((mode, layers, info))
        try:
            out = model(obj, x, *args, **kw)
            with Path("gate-steps").open("a") as f:
                print(json.dumps(info), file=f)
            return out
        finally:
            context.reset(key)

    @wraps(native)
    def run_layer(module, inputs, cache):
        current = context.get()
        if current is None or id(module) not in current[1]:
            return native(module, inputs, cache)
        mode, layers, info = current
        layers.remove(id(module))
        if inputs.shape[1] != 4096:
            return native(module, inputs, cache)
        info[1] += 1
        if mode == "stock":
            return native(module, inputs, cache)
        if inputs.shape != (1, 4096, 2048) or not g._qwen4_prefill_eligible(
            module, inputs, None, cache
        ):
            raise RuntimeError("Unsupported gate input")
        scores = module._project_gates(inputs)
        state = [cache[0], cache[1]]
        parts = []
        for i in (0, 2048):
            span = slice(i, i + 2048)
            view = Controls(module, [mx.contiguous(v[:, span]) for v in scores])
            parts.append(native(view, inputs[:, span], state))
        y = mx.concatenate(parts, axis=1)
        if mode == "proof":
            ref = native(module, inputs, cache)
            bits = compare(mx, [ref, cache[0], cache[1]], [y, *state])
            if not all(bits):
                raise RuntimeError(f"Full layer mismatch {info[1]} {bits}")
            info[2] += len(bits)
            return ref
        cache[0], cache[1] = state
        if hasattr(cache, "advance"):
            cache.advance(4096)
            q35._qwen3_5_advance_lengths_info(cache, 4096)
        return y

    g._qwen4_prefill = run_layer
    q.Qwen4ExpModel.__call__ = outer
