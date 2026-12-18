"""Token-free counters for the pinned singleton verifier, never used for decisions."""

from functools import wraps
import json
import time


def install(routes=False):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    counts = None
    if routes:
        from route_trace import RouteCounts

        counts = RouteCounts()

    verify = bg._run_verify_cycle_chain
    finish = bg._log_mtp_stats
    boundary = bg._materialize_mtp_boundary_emit

    @wraps(boundary)
    def materialize(batch, state):
        width = getattr(state, "_lab_reference_width", 0)
        state.stats._lab_boundaries.append([state.stats.cycles, width])
        state._lab_reference_width = 0
        return boundary(batch, state)

    @wraps(verify)
    def measure(batch, state, *args, **kwargs):
        if (
            len(batch.tokens) != 1
            or kwargs.get("defer_commit")
            or kwargs.get("verify_result") is not None
        ):
            raise RuntimeError("Trace requires synchronous singleton dispatch")
        stats = state.stats
        if not hasattr(stats, "_lab_cycles"):
            stats._lab_cycles = []
            stats._lab_boundaries = []
        ref = getattr(state, "_lab_reference_width", 0)
        state._lab_reference_width = 0
        width = int(state.drafts.shape[0])
        copied = state.copy_drafts
        if ref and (not copied or ref != width):
            raise RuntimeError("Reference marker disagrees with dispatch")
        source = "ref" if ref else "copy" if copied else "head"
        total = stats.copy_accepted if copied else stats.accepts
        if counts:
            counts.begin()
        t = time.perf_counter_ns()
        result = verify(batch, state, *args, **kwargs)
        elapsed = (time.perf_counter_ns() - t) / 1e6
        accepted = (stats.copy_accepted if copied else stats.accepts) - total
        if counts:
            counts.finish(stats, source, width, accepted)
        stats._lab_cycles.append([source, width, accepted, round(elapsed, 5)])
        return result

    @wraps(finish)
    def flush(uid, stats, finish_reason):
        if hasattr(stats, "_lab_cycles"):
            payload = dict(
                windows=stats._lab_cycles,
                boundaries=stats._lab_boundaries,
                head=[sum(stats.depth_drafted), stats.accepts],
                copy=[stats.copy_drafted, stats.copy_accepted],
                emits=[
                    stats.init_emits,
                    stats.draft_emits,
                    stats.bonus_emits,
                    stats.verify_emits,
                ],
            )
            if counts:
                payload["routes"] = stats._lab_routes
            print(
                "LAB_WINDOWS=" + json.dumps(payload, separators=(",", ":")), flush=True
            )
        return finish(uid, stats, finish_reason)

    bg._materialize_mtp_boundary_emit = materialize
    bg._run_verify_cycle_chain = measure
    bg._log_mtp_stats = flush
