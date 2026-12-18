"""Two-row weight sharing, confined to the four-row greedy target in the lab."""

from contextvars import ContextVar
from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path

from hc_rows import eligible, project


def allow(greedy, width, copied, distance):
    return greedy and width == 3 and not copied and (not distance or distance > 4)


def install(*, mixer=False):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    verify = bg._run_verify_cycle_chain
    forward = bg._call_backbone_captured
    log = bg._log_mtp_stats
    enabled = ContextVar("hc_eligible", default=None)
    active = ContextVar("hc_active", default=None)
    marker = Path("hc-on")
    installed = False

    def patch():
        from mlx_vlm.models.qwen4_exp import language as q

        h = q.hc_fused
        old = h._kernel_up_mix
        weights = {}

        @wraps(old)
        def route(x, parts, rows, hc, hidden, lowrank, dtype, up, inject):
            record = active.get()
            if record is None:
                return old(x, parts, rows, hc, hidden, lowrank, dtype, up, inject)
            if id(up) not in weights:
                if not eligible(mx, x, parts, rows, hc, hidden, lowrank, dtype, up):
                    return old(x, parts, rows, hc, hidden, lowrank, dtype, up, inject)
                weights[id(up)] = up
            if (rows, hc, hidden, lowrank, dtype) != (4, 4, 2048, 256, mx.bfloat16):
                return old(x, parts, rows, hc, hidden, lowrank, dtype, up, inject)
            out = project(h, mx, 2, x, parts, up, inject)
            record["calls"] += 1
            return out

        if mixer:
            import mixer_rows

            original = h._kernel_norm_down

            @wraps(original)
            def down(*args):
                record = active.get()
                if record is None:
                    return original(*args)
                output = mixer_rows.project(h, mx, mixer_rows.TILES["pairteams"], *args)
                record["down"] = record.get("down", 0) + 1
                return output

            h._kernel_norm_down = down
        h._kernel_up_mix = route

    @wraps(forward)
    def primary(model, inputs, cache, *args, **kwargs):
        record = enabled.get()
        if record is None or inputs.shape != (1, 4) or kwargs.get("n_confirmed") != 1:
            return forward(model, inputs, cache, *args, **kwargs)
        token = active.set(record)
        prev = record["calls"]
        try:
            result = forward(model, inputs, cache, *args, **kwargs)
        finally:
            active.reset(token)
        if record["calls"] != prev + 81 or (mixer and record.get("down") != prev + 81):
            raise RuntimeError("Incomplete four-row kernel coverage")
        record["active"] += 1
        return result

    @contextmanager
    def scope(record):
        nonlocal installed
        if not installed:
            patch()
            installed = True
        token = enabled.set(record)
        try:
            yield
        finally:
            enabled.reset(token)

    @wraps(verify)
    def cycle(batch, state, **kwargs):
        stats = state.stats
        if not hasattr(stats, "_lab_hc"):
            stats._lab_hc = (
                dict(calls=0, active=0, excluded=0) if marker.exists() else None
            )
        record = stats._lab_hc
        if record is None:
            return verify(batch, state, **kwargs)
        if (
            len(batch.tokens) != 1
            or kwargs.get("defer_commit")
            or kwargs.get("verify_result") is not None
        ):
            raise RuntimeError("Expected an isolated target")
        align = int(getattr(batch.model, "_omlx_mtp_commit_align", 0) or 0)
        distance = align - len(batch.tokens[0]) % align if align else 0
        if not allow(
            bg._is_greedy(batch), int(state.drafts.size), state.copy_drafts, distance
        ):
            record["excluded"] += 1
            return verify(batch, state, **kwargs)
        with scope(record):
            return verify(batch, state, **kwargs)

    @wraps(log)
    def finish(uid, stats, reason):
        record = getattr(stats, "_lab_hc", None)
        if record is not None:
            Path("hc-results").write_text(json.dumps(record))
        return log(uid, stats, reason)

    bg._call_backbone_captured = primary
    bg._run_verify_cycle_chain = cycle
    bg._log_mtp_stats = finish
    return scope
