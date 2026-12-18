"""Disposable four-row rollback replays. Never use replay logits for generation."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
from itertools import permutations
from pathlib import Path
import random
from time import perf_counter_ns as clock

from replay_cache import copy_cache

STARTS = (3, 11, 23)
REPEATS = 12


def schedule(cycle):
    """Interleave prefixes and counterbalance the three arms within each prefix."""
    rng = random.Random(6409 + cycle)
    for rep in range(REPEATS):
        lengths = list(range(4))
        rng.shuffle(lengths)
        for accepted in lengths:
            modes = ["stock", "eager"]
            if accepted < 3:
                modes.append("ready")
            orders = list(permutations(modes))
            for mode in orders[rep % len(orders)]:
                yield rep, accepted, mode


def position(cache):
    offsets = [
        (int(c.offset), int(c._index_offset))
        for c in cache
        if hasattr(c, "_index_offset")
    ]
    if len(offsets) != 10 or len({p for pair in offsets for p in pair}) != 1:
        raise RuntimeError("Unexpected sparse offsets")
    return offsets[0][0]


def snapshot(mx, cache, result):
    """Only called on proof runs, before any subsequent updates to this cache."""
    ordered = [*result[:2]]
    layout = []
    for c in cache:
        state = c.state
        is_qsa = hasattr(c, "_index_offset")
        layout.append((is_qsa, len(state)))
        if (
            getattr(c, "_qwen4_exp_ple_speculative_state", None) is not None
            or getattr(c, "_speculation", None) is not None
        ):
            raise RuntimeError("Incomplete rollback")
        ordered.extend(state)
    if (
        layout.count((True, 4)) != 10
        or layout.count((False, 4)) != 1
        or layout.count((False, 2)) != 29
    ):
        raise RuntimeError(f"Unexpected cache layout {layout}")
    frozen = [mx.array(a) for a in ordered]
    mx.eval(frozen)
    return frozen


def check(mx, ref, candidate):
    tests = []
    for a, b in zip(ref, candidate, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise RuntimeError("Changed array metadata")
        tests.append(mx.array_equal(mx.view(a, mx.uint8), mx.view(b, mx.uint8)))
    if len(tests) != 208 or not mx.all(mx.stack(tests)).item():
        raise RuntimeError("Mismatch after rollback or continuation")
    return len(tests)


@contextmanager
def strategy(g, mode, bank, proof):
    """Change only the first window, in a synchronous single-request worker."""
    original = g._qwen4_state_after
    step = g.qwen4_verify_step_fused
    deferred = g._QWEN4_VERIFY_DEFERRED_STATES
    if not deferred:
        raise RuntimeError("Expected stock deferred GDN")
    history = []
    it = iter(bank)

    def record(*args):
        x = original(*args)
        bank.append(x)
        return x

    def ready(*args):
        return next(it)

    def observe(*args):
        value = step(*args)
        if int(args[0].shape[1]) == 4:
            history.append(value[2] is not None)
        return value

    try:
        if proof:
            g.qwen4_verify_step_fused = observe
        if mode == "eager":
            g._QWEN4_VERIFY_DEFERRED_STATES = False
        elif mode == "ready":
            g._qwen4_state_after = ready
        elif proof:
            g._qwen4_state_after = record
        yield
        if proof and history != [mode == "eager"] * 30:
            raise RuntimeError("Unexpected history path")
        if mode == "ready" and next(it, None) is not None:
            raise RuntimeError("Unused precomputed states")
    finally:
        g._qwen4_state_after = original
        g._QWEN4_VERIFY_DEFERRED_STATES = deferred
        g.qwen4_verify_step_fused = step


def replay(bg, mx, g, forward, model, inputs, source, cycle, kwargs):
    if (
        inputs.shape != (1, 4)
        or kwargs.get("n_confirmed") != 1
        or kwargs.get("capture_layer_ids")
    ):
        raise RuntimeError("Unexpected verifier window")
    base = position(source)
    banks = [[] for _ in range(4)]

    def run(accepted, mode, proof):
        cache = copy_cache(source)
        mx.eval(inputs, [c.state for c in cache])
        mx.synchronize()
        with strategy(g, mode, banks[accepted], proof):
            start = clock()
            first = forward(model, inputs, cache, **kwargs)
            mx.eval(first[0], first[1])
            pivot = clock()
            if position(cache) != base + 4 or not bg._chain_rollback(
                model, cache, accepted, 3, first[2]
            ):
                raise RuntimeError("First rollback failed")
        kept = base + accepted + 1
        if position(cache) != kept:
            raise RuntimeError("Accepted prefix mismatch")
        before = snapshot(mx, cache, first) if proof else []
        # A forced-prefix test, with a dependent next token and fixed draft tail.
        head = mx.argmax(first[0][:, accepted, :], axis=-1).astype(inputs.dtype)
        following = mx.concatenate([head[:, None], inputs[:, 1:]], axis=1)
        second = forward(model, following, cache, **kwargs)
        mx.eval(second[0], second[1])
        mx.synchronize()
        end = clock()
        if (
            not bg._chain_rollback(model, cache, 3, 3, second[2])
            or position(cache) != kept + 4
        ):
            raise RuntimeError("Continuation rollback failed")
        if proof:
            return before + snapshot(mx, cache, second)
        return [pivot - start, end - pivot]

    proofs = []
    for accepted in range(4):
        ref = run(accepted, "stock", True)
        if len(banks[accepted]) != (30 if accepted < 3 else 0):
            raise RuntimeError("Unexpected recurrent reconstruction count")
        for mode in ("eager", "ready") if accepted < 3 else ("eager",):
            proofs.append([accepted, mode, check(mx, ref, run(accepted, mode, True))])
        del ref
    timings = [[rep, a, mode, *run(a, mode, False)] for rep, a, mode in schedule(cycle)]
    return dict(proofs=proofs, timings=timings)


def install():
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    active = ContextVar("gdn", default=None)
    chain = bg._run_verify_cycle_chain
    forward = bg._call_backbone_captured
    g = None

    def attach():
        from omlx.patches import qwen35_gdn_prework

        fused = qwen35_gdn_prework.qwen35_gdn_verify_fused
        old = fused.record_deferred_states

        @wraps(old)
        def count(*args):
            row = active.get()
            if row is not None:
                if args[3] is None or args[4] != row["width"] + 1:
                    raise RuntimeError("Unexpected deferred state")
                row["deferred"] += 1

                def track(keep):
                    row["kept"].append(int(keep))
                    return args[5](keep)

                return old(*args[:5], track)
            return old(*args)

        fused.record_deferred_states = count
        return qwen35_gdn_prework

    @wraps(forward)
    def measure(model, inputs, cache, *args, **kwargs):
        row = active.get()
        if row is not None and row.pop("capture", False):
            if args or row["copy"] or "replay" in row:
                raise RuntimeError("Expected one MTP verification")
            token = active.set(None)
            try:
                row["replay"] = replay(
                    bg, mx, g, forward, model, inputs, cache, row["cycle"], kwargs
                )
            finally:
                active.reset(token)
        return forward(model, inputs, cache, *args, **kwargs)

    @wraps(chain)
    def observe(batch, state, *args, **kwargs):
        nonlocal g
        if not Path("probe-gdn").exists():
            return chain(batch, state, *args, **kwargs)
        if g is None:
            g = attach()
        if (
            len(batch.tokens) != 1
            or kwargs.get("defer_commit")
            or kwargs.get("verify_result") is not None
        ):
            raise RuntimeError("Require singleton dispatch")
        stats = state.stats
        row = dict(
            cycle=int(stats.cycles),
            width=int(state.drafts.size),
            copy=bool(state.copy_drafts),
            deferred=0,
            kept=[],
        )
        prev = stats.accepts + stats.copy_accepted
        index = getattr(stats, "_lab_gdn_samples", 0)
        if (
            index < len(STARTS)
            and row["cycle"] >= STARTS[index]
            and not row["copy"]
            and row["width"] == 3
        ):
            row["capture"] = True
            stats._lab_gdn_samples = index + 1
        token = active.set(row)
        try:
            start = clock()
            result = chain(batch, state, *args, **kwargs)
            elapsed = clock() - start
        finally:
            active.reset(token)
        row["accepted"] = int(stats.accepts + stats.copy_accepted - prev)
        kept = row.pop("kept")
        if kept and set(kept) != {row["accepted"] + 1}:
            raise RuntimeError("Unexpected restored prefix length")
        row["resolved"] = len(kept)
        if "capture" in row:
            raise RuntimeError("Missing replay")
        if "replay" not in row:
            row["host_ns"] = elapsed
        with open("gdn-results", "a") as f:
            print(json.dumps(row), file=f)
        return result

    bg._call_backbone_captured = measure
    bg._run_verify_cycle_chain = observe
