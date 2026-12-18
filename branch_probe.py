"""Observe single-stream verifier trajectories without returning alternative tokens."""

from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path


def install(
    probe,
    *,
    budget=False,
    joint=None,
    deep=None,
    dispatch=False,
    bands=False,
    expert=None,
    width=None,
):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    if bands:
        import band_probe
    if dispatch:
        import dispatch_probe
    if joint or expert:
        import joint_probe
    if budget:
        import verifier_budget
    if probe:
        import branch_replay as replay

        replay.observe_head(bg)

    chain = bg._run_verify_cycle_chain
    finish = bg._log_mtp_stats
    targets = bg._greedy_targets
    active = ContextVar("rank_window", default=None)
    if width:
        import width_probe

        monitor = width_probe.watch(bg, active, width[1])
    if deep:
        import depth_probe

        depth_probe.watch(bg, active)
    marker = Path("rank-on")

    @wraps(targets)
    def capture(logprobs):
        out = targets(logprobs)
        window = active.get()
        if window is not None:
            window.append(logprobs if bands else out)
        return out

    @wraps(chain)
    def observe(batch, state, **kwargs):
        stats = state.stats
        if not hasattr(stats, "_rank_windows"):
            stats._rank_windows = [] if marker.exists() else None
        windows = stats._rank_windows
        if windows is None:
            return chain(batch, state, **kwargs)
        if (
            len(batch.tokens) != 1
            or state.controller is not None
            or not bg._is_greedy(batch)
            or state.queue
            or kwargs.get("defer_commit")
            or any(
                kwargs.get(k) is not None
                for k in (
                    "verify_result",
                    "greedy_result",
                    "commit_cache",
                    "draft_jobs",
                )
            )
        ):
            raise RuntimeError("Expected synchronous singleton greedy dispatch")
        copied = bool(state.copy_drafts)
        prev = stats.accepts + stats.copy_accepted
        anchor, proposed = state.next_main, state.drafts
        details = (
            depth_probe.measure(bg, batch, state, windows, reverse=deep == "F")
            if deep
            else {}
        )
        if width:
            details = width_probe.measure(
                bg, batch, state, len(windows), width, monitor
            )
        if probe:
            details = replay.prepare(bg, batch, state, len(windows))
        if budget:
            details = verifier_budget.measure(bg, batch, state, len(windows))
        if joint or expert:
            details = joint_probe.measure(
                bg,
                batch,
                state,
                len(windows),
                hc=joint == "H",
                down=joint == "C",
                mixer=joint == "I",
                launch=joint == "N",
                expert=expert,
                overlap=joint == "1",
            )
        if dispatch:
            details = dispatch_probe.prepare(bg, batch, state, len(windows))
        if bands:
            details = band_probe.observe(bg, stats, state, batch, copied)
        captured = []
        token = active.set(captured)
        try:
            if dispatch:
                with dispatch_probe.observe(stats, details, copied):
                    result = chain(batch, state, **kwargs)
            else:
                result = chain(batch, state, **kwargs)
        finally:
            active.reset(token)
        accepted = int(stats.accepts + stats.copy_accepted - prev)
        ids = proposed.tolist()
        emitted = [int(x[0]) for x in state.queue]
        if (
            accepted > len(ids)
            or emitted[:accepted] != ids[:accepted]
            or len(emitted) not in (accepted + 1, accepted + 2)
        ):
            raise RuntimeError("Invalid emitted prefix")
        if probe:
            (raw,) = captured
            replay.measure(details, copied, ids, raw.tolist(), accepted, emitted)
        if bands and not copied:
            (prior,) = captured
            if prior.shape != (4, band_probe.VOCAB):
                raise RuntimeError(f"Unexpected prior {prior.shape}")
            stats._band_prior = prior
        if width:
            details = width_probe.finish(details, batch, state, emitted, accepted)
        windows.append(([anchor.item(), copied, ids, accepted, emitted], details))
        return result

    @wraps(finish)
    def flush(uid, stats, reason):
        windows = getattr(stats, "_rank_windows", None)
        if windows is not None:
            if len(windows) != stats.cycles or not windows:
                raise RuntimeError("Incomplete trajectory")
            result = dict(
                trajectory_sha256=sha256(
                    json.dumps(
                        [row for row, _ in windows], separators=(",", ":")
                    ).encode()
                ).hexdigest(),
                queued=sum(len(row[-1]) for row, _ in windows),
                copies=int(stats.copy_cycles),
                rejections=int(stats.rejects),
            )
            if width:
                result["width"] = width_probe.summarize(windows)
            if bands:
                result["bands"] = band_probe.summarize(windows)
                stats._band_prior = None
            if dispatch:
                result["dispatch"] = dispatch_probe.summarize(windows)
            if deep:
                result["depth"] = depth_probe.summarize(windows)
            if probe:
                result.update(replay.summarize(windows))
            if budget:
                result["budget"] = [data for _, data in windows if data]
            if joint or expert:
                result["joint"] = [data for _, data in windows if data]
            Path("rank-results").write_text(json.dumps(result, allow_nan=False))
        return finish(uid, stats, reason)

    if probe or bands:
        bg._greedy_targets = capture
    bg._run_verify_cycle_chain = observe
    bg._log_mtp_stats = flush
