"""Opt-in shared-expert launch beside top-k, for isolated greedy trials."""

from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path

from hc_path import allow
from overlap_probe import Overlap


def install():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches import qwen35_moe_routed_decode as m

    verify = bg._run_verify_cycle_chain
    forward = bg._call_backbone_captured
    finish = bg._log_mtp_stats
    enabled = ContextVar("overlap_window", default=None)
    active = ContextVar("overlap_target", default=None)
    blocks = {}
    marker = Path("shared-on")
    installed = False

    def patch():
        import mlx.core as mx
        from mlx_vlm.models.qwen4_exp import language as q

        cls = q._Qwen4Verifier
        original = cls._feed_forward

        @wraps(original)
        def dispatch(verifier, layer, x):
            record = active.get()
            if record is None:
                return original(verifier, layer, x)
            if x.shape != (1, 4, 2048) or x.dtype != mx.bfloat16:
                raise RuntimeError("Unexpected FFN layout")
            op = blocks.get(id(layer))
            if op is None:
                p = m.cached_per_module(
                    layer, "_omlx_routed_decode_plan", m._build_plan, depth=2
                )
                if (
                    p is None
                    or not m._WINDOW_PROVEN
                    or m._WINDOW_DISABLED
                    or m._DISABLED
                ):
                    raise RuntimeError("Unverified expert plan")
                op = blocks[id(layer)] = Overlap(layer, p)
            if layer is not op.layer:
                raise RuntimeError("Expert layer changed")
            record["calls"] += 1
            return op.run(x.reshape(4, 2048), "topk")[-1].reshape(x.shape)

        cls._feed_forward = dispatch

    @wraps(forward)
    def primary(model, inputs, cache, *args, **kwargs):
        rec = enabled.get()
        if rec is None or inputs.shape != (1, 4) or kwargs.get("n_confirmed") != 1:
            return forward(model, inputs, cache, *args, **kwargs)
        before = rec["calls"]
        token = active.set(rec)
        try:
            out = forward(model, inputs, cache, *args, **kwargs)
        finally:
            active.reset(token)
        if rec["calls"] != before + 40 or len(blocks) != 40:
            raise RuntimeError("Incomplete expert coverage")
        rec["active"] += 1
        return out

    @wraps(verify)
    def cycle(batch, state, **kw):
        nonlocal installed
        stats = state.stats
        if not hasattr(stats, "_lab_shared"):
            stats._lab_shared = (
                dict(active=0, skips=0, calls=0) if marker.exists() else None
            )
        rec = stats._lab_shared
        if rec is None:
            return verify(batch, state, **kw)
        if (
            len(batch.tokens) != 1
            or state.controller is not None
            or kw.get("defer_commit")
            or kw.get("verify_result") is not None
        ):
            raise RuntimeError("Expected one synchronous request")
        align = int(getattr(batch.model, "_omlx_mtp_commit_align", 0) or 0)
        dist = align - len(batch.tokens[0]) % align if align else 0
        if not allow(
            bg._is_greedy(batch), state.drafts.size, state.copy_drafts, dist
        ) or bg._live_processors(bg._proc_list(batch), 4):
            rec["skips"] += 1
            return verify(batch, state, **kw)
        if not installed:
            patch()
            installed = True
        before = rec["active"]
        token = enabled.set(rec)
        try:
            return verify(batch, state, **kw)
        finally:
            enabled.reset(token)
            if rec["active"] == before:
                rec["skips"] += 1

    @wraps(finish)
    def flush(uid, stats, reason):
        rec = getattr(stats, "_lab_shared", None)
        if rec is not None:
            if rec["active"] + rec["skips"] != stats.cycles:
                raise RuntimeError("Unexpected overlap cycles")
            Path("shared-results").write_text(json.dumps(rec))
        return finish(uid, stats, reason)

    bg._call_backbone_captured = primary
    bg._run_verify_cycle_chain = cycle
    bg._log_mtp_stats = flush
