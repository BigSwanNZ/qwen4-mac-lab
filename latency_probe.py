"""Observe dependent draft/verify cycles on the pinned singleton path."""

from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path
from time import perf_counter_ns as clock

MODES = ("async", "entry", "split", "dispatch")
FIELDS = (
    "cycle",
    "copy",
    "width",
    "accepted",
    "gap",
    "elapsed",
    "entry",
    "backbone",
    "build",
    "materialize",
    "sample",
    "cache",
    "head",
    "dispatch",
    "boundary",
)


def order(job_index, rep):
    # Rotate starting arms by prompt and reverse each sequence on pass two.
    modes = MODES[job_index:] + MODES[:job_index]
    return modes if rep == 0 else modes[::-1]


def install():
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    chain = bg._run_verify_cycle_chain
    forward = bg._call_backbone_captured
    draft = bg._chain_next_drafts
    finish = bg._log_mtp_stats
    active = ContextVar("latency", default=None)

    @wraps(forward)
    def measure(*args, **kwargs):
        row = active.get()
        if row is None:
            return forward(*args, **kwargs)
        if "build" in row:
            if row["boundary"] or args[1].shape != (1, 1):
                raise RuntimeError("Unexpected second target call")
            row["boundary"] = 1
        elif args[1].shape != (1, row["width"] + 1):
            raise RuntimeError("Invalid target width")
        t = clock()
        result = forward(*args, **kwargs)
        row["build"] = row.get("build", 0) + clock() - t
        if row["mode"] == "split":
            t = clock()
            mx.eval(result[0], result[1])
            row["materialize"] += clock() - t
        return result

    @wraps(draft)
    def submit(batch, state, *args, **kwargs):
        result = draft(batch, state, *args, **kwargs)
        row = active.get()
        if row is not None and row["mode"] == "dispatch" and int(state.drafts.size):
            t = clock()
            mx.eval(state.drafts)
            row["dispatch"] += clock() - t
        return result

    def times(stats):
        return (
            stats.backbone_ms,
            stats.sample_ms,
            stats.cache_ops_ms,
            stats.mtp_head_ms,
        )

    @wraps(chain)
    def observe(batch, state, *args, **kwargs):
        stats = state.stats
        if not hasattr(stats, "_lab_mode"):
            path = Path("probe-latency")
            stats._lab_mode = path.read_text() if path.exists() else None
            stats._lab_windows = []
        mode = stats._lab_mode
        if mode is None:
            return chain(batch, state, *args, **kwargs)
        if (
            mode not in MODES
            or len(batch.tokens) != 1
            or kwargs.get("defer_commit")
            or kwargs.get("verify_result") is not None
        ):
            raise RuntimeError("Expected singleton latency probe")
        start = clock()
        row = dict(
            mode=mode,
            cycle=int(stats.cycles),
            copy=int(state.copy_drafts),
            width=int(state.drafts.size),
            gap=start - getattr(stats, "_lab_end", start),
            entry=0,
            materialize=0,
            dispatch=0,
            boundary=0,
        )
        prev = stats.accepts + stats.copy_accepted
        before = times(stats)
        token = active.set(row)
        try:
            if mode in ("entry", "split"):
                t = clock()
                mx.eval(state.drafts)
                row["entry"] = clock() - t
            result = chain(batch, state, *args, **kwargs)
        finally:
            active.reset(token)
        stats._lab_end = clock()
        row["elapsed"] = stats._lab_end - start
        row["accepted"] = int(stats.accepts + stats.copy_accepted - prev)
        for name, a, b in zip(
            ("backbone", "sample", "cache", "head"), before, times(stats)
        ):
            row[name] = round((b - a) * 1e6)
        stats._lab_windows.append([row[field] for field in FIELDS])
        return result

    @wraps(finish)
    def flush(uid, stats, reason):
        if getattr(stats, "_lab_mode", None) is not None:
            Path("latency-results").write_text(
                json.dumps(dict(mode=stats._lab_mode, windows=stats._lab_windows))
            )
        return finish(uid, stats, reason)

    bg._call_backbone_captured = measure
    bg._chain_next_drafts = submit
    bg._run_verify_cycle_chain = observe
    bg._log_mtp_stats = flush
