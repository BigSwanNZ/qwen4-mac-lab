"""Greedy diagnostic only. Measure how much the same drafts would cost if free."""

from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path

PASSES = 4


def plan():
    yield "capture", 0
    for rep in range(PASSES):
        for mode in ("stock", "ready") if rep % 2 == 0 else ("ready", "stock"):
            yield mode, rep


def install():
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    chain = bg._run_verify_cycle_chain
    draft = bg._chain_next_drafts
    finish = bg._log_mtp_stats
    active = ContextVar("head_cost", default=None)
    proposals = []
    pilot = []
    pilot_inputs = None
    marker = Path("probe-ceiling")

    @wraps(draft)
    def propose(batch, state, hidden, committed, *args, **kwargs):
        sample = active.get()
        if sample is None:
            return draft(batch, state, hidden, committed, *args, **kwargs)
        mode = sample["mode"]
        key = (int(committed.size), kwargs.get("depth"))
        i = sample["calls"]
        sample["calls"] += 1
        if mode != "capture" and (i >= len(proposals) or proposals[i][0] != key):
            raise RuntimeError("Changed draft workload")
        if mode == "ready":
            # Only proposal work is removed. The parent still performs context
            # copying, target verification, acceptance and target cache rollback.
            state.drafts = proposals[i][1]
            state.draft_lps = []
            state.draft_accept_lps = []
            sample["reused"] += 1
            return
        result = draft(batch, state, hidden, committed, *args, **kwargs)
        if mode == "capture":
            proposals.append((key, state.drafts))
        return result

    @wraps(chain)
    def observe(batch, state, *args, **kwargs):
        stats = state.stats
        if not hasattr(stats, "_lab_cost"):
            mode = marker.read_text() if marker.exists() else None
            if mode is None:
                stats._lab_cost = None
            else:
                if mode not in ("capture", "stock", "ready") or not bg._is_greedy(
                    batch
                ):
                    raise RuntimeError("Only synthetic greedy requests supported")
                if mode == "capture":
                    proposals.clear()
                    pilot.clear()
                stats._lab_cost = dict(
                    mode=mode, inputs=[], steps=[], calls=0, reused=0
                )
        sample = stats._lab_cost
        if sample is None:
            return chain(batch, state, *args, **kwargs)
        if (
            len(batch.tokens) != 1
            or state.controller is not None
            or kwargs.get("verify_result") is not None
            or kwargs.get("defer_commit")
            or kwargs.get("draft_jobs") is not None
        ):
            raise RuntimeError("Expected fixed-depth singleton")
        width = int(state.drafts.size)
        copied = bool(state.copy_drafts)
        prev = stats.accepts + stats.copy_accepted
        sample["inputs"].extend([state.next_main, state.drafts])
        token = active.set(sample)
        try:
            result = chain(batch, state, *args, **kwargs)
        finally:
            active.reset(token)
        sample["steps"].append(
            (width, copied, int(stats.accepts + stats.copy_accepted - prev))
        )
        return result

    @wraps(finish)
    def flush(uid, stats, reason):
        nonlocal pilot_inputs
        sample = getattr(stats, "_lab_cost", None)
        if sample is not None:
            steps = sample.pop("steps")
            inputs = mx.concatenate(sample.pop("inputs"))
            if sample["mode"] == "capture":
                pilot.extend(steps)
                pilot_inputs = inputs
                mx.eval(inputs, [v for _, v in proposals])
            if (
                steps != pilot
                or len(steps) != stats.cycles
                or sample["calls"] != len(proposals)
                or not mx.array_equal(inputs, pilot_inputs).item()
            ):
                raise RuntimeError("Changed target inputs or acceptance")
            sample["verified_rows"] = int(inputs.size)
            sample["matched"] = True
            Path("ceiling-results").write_text(json.dumps(sample))
        return finish(uid, stats, reason)

    bg._chain_next_drafts = propose
    bg._run_verify_cycle_chain = observe
    bg._log_mtp_stats = flush
