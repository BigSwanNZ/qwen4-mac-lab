"""Greedy-only shadow branches, extra rows and partial commits on disposable caches."""

from functools import wraps
from pathlib import Path
from time import perf_counter_ns as clock

from gdn_probe import position, snapshot
from replay_cache import copy_cache

BINS = (2, 3, 4, 8, 16, 64)
WIDTHS = (4, 5, 7)
REPS = 6
SITES = (0, 67, 173)


def prefix(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def observe_head(bg):
    """Recreate the same committed fold on a detached head, then fork twice."""
    import mlx.core as mx

    original = bg._chain_next_drafts
    marker = Path("rank-on")

    @wraps(original)
    def observe(batch, state, hidden, committed, prev, *args, **kwargs):
        if not marker.exists():
            return original(batch, state, hidden, committed, prev, *args, **kwargs)
        if not bg._is_greedy(batch) or len(batch.tokens) != 1:
            raise RuntimeError("Unexpected draft request")
        state._rank_fork = None
        if kwargs.get("depth") == 0 or bg._live_processors(bg._proc_list(batch), 4):
            return original(batch, state, hidden, committed, prev, *args, **kwargs)

        model = batch.model
        # Boundary materialization can start after the previous speculative tail.
        # Preserve the physical offset exactly as entered by the stock worker.
        excess = {int(c.offset) - state.hist_offset for c in state.mtp_cache}
        if excess != {0} and not (excess == {2} and state.boundary_emit_pending):
            raise RuntimeError("Unknown head history")
        shift = excess.pop()
        cache = copy_cache(state.mtp_cache)
        out = original(batch, state, hidden, committed, prev, *args, **kwargs)
        logits, h = model.mtp_forward(
            bg._head_input(model, hidden),
            committed.reshape(1, -1),
            cache,
            return_hidden=True,
            logits_keep=1,
        )
        lp = bg._logprobs(logits[:, -1, :])[0]
        if not mx.array_equal(lp, state.draft_lps[0]).item() or not all(
            int(c.offset) == state.hist_offset + shift for c in cache
        ):
            raise RuntimeError("Changed detached fold")

        def extend(root):
            arm = copy_cache(cache)
            x = h[:, -1:]
            ids = [root]
            for _ in range(2):
                score, x = model.mtp_forward(
                    x, ids[-1].reshape(1, 1), arm, return_hidden=True
                )
                ids.append(
                    mx.argmax(bg._logprobs(score[:, -1, :]), axis=-1).astype(mx.uint32)
                )
                mx.async_eval(x, ids[-1])
            return mx.concatenate(ids)

        primary = extend(state.drafts[:1])
        if not mx.array_equal(primary, state.drafts).item():
            raise RuntimeError("Changed detached primary")
        mx.synchronize()
        start = clock()
        scores = mx.where(mx.arange(lp.size) == primary[0], -float("inf"), lp)
        other = mx.argmax(scores).astype(mx.uint32).reshape(1)
        mx.eval(other)
        chosen = clock()
        alt = extend(other)
        mx.eval(alt)
        mx.synchronize()
        cost = clock() - start
        if other.item() == primary[0].item() or not all(
            int(c.offset) == state.hist_offset + shift for c in cache
        ):
            raise RuntimeError("Invalid alternative")
        state._rank_fork = (alt, chosen - start, cost, shift)
        return out

    bg._chain_next_drafts = observe


def forward(bg, model, ids, cache):
    return bg._call_backbone_captured(model, ids, cache, n_confirmed=1)


def rollback(bg, model, cache, result, base, n, accepted):
    if (
        position(cache) != base + n
        or not bg._chain_rollback(model, cache, accepted, n - 1, result[2])
        or position(cache) != base + 1 + accepted
    ):
        raise RuntimeError("Incorrect replay position")


def order():
    from itertools import permutations

    for seq in permutations(WIDTHS):
        yield from seq


def price(bg, batch, primary, alt):
    """Serial width proxies only. Always drop added rows and check the next call."""
    import mlx.core as mx

    model, source = batch.model, batch.prompt_cache
    base = position(source)
    data = mx.concatenate([primary, alt])

    def run(w, proof):
        cache = copy_cache(source)
        ids = data[None, :w]
        mx.eval(ids, [c.state for c in cache])
        mx.synchronize()
        start = clock()
        first = forward(bg, model, ids, cache)
        mx.eval(first[0], first[1])
        mid = clock()
        rollback(bg, model, cache, first, base, w, 0)
        if proof:
            saved = snapshot(mx, cache, (first[0][:, :4], first[1][:, :4]))
        head = bg._greedy_targets(bg._logprobs(first[0][:, 0])).astype(ids.dtype)
        tail = mx.concatenate([head, primary[1:]])
        second = forward(bg, model, tail[None, :], cache)
        mx.eval(second[0], second[1])
        rollback(bg, model, cache, second, base + 1, 4, 3)
        mx.synchronize()
        end = clock()
        if proof:
            return saved + snapshot(mx, cache, second)
        return [mid - start, end - mid]

    ref = run(4, True)
    differences = []
    for w in WIDTHS[1:]:
        other = run(w, True)
        if len(other) != 208:
            raise RuntimeError("Incomplete proof")
        checks = []
        for a, b in zip(ref, other, strict=True):
            if a.dtype != b.dtype or a.shape != b.shape:
                raise RuntimeError("Changed replay layout")
            checks.append(mx.array_equal(mx.view(a, mx.uint8), mx.view(b, mx.uint8)))
        same = mx.stack(checks).tolist()
        differences.append([sum(not ok for ok in same[i : i + 104]) for i in (0, 104)])
        del other
    del ref
    costs = [run(w, False) for w in order()]
    if position(source) != base:
        raise RuntimeError("Replay modified source")
    return dict(differences=differences, costs=costs)


def prepare(bg, batch, state, cycle):
    import mlx.core as mx

    align = int(getattr(batch.model, "_omlx_mtp_commit_align", 0) or 0)
    distance = align - len(batch.tokens[0]) % align if align else 0
    data = dict(lps=state.draft_lps, distance=distance)
    if state.copy_drafts:
        return data
    if len(state.draft_lps) != 3 or int(state.drafts.size) != 3:
        raise RuntimeError("Expected depth three dense drafts")
    if state._rank_fork is None or bg._live_processors(bg._proc_list(batch), 4):
        return data
    alt, choose_ns, head_ns, shift = state._rank_fork
    data["shift"] = shift
    primary = mx.concatenate([state.next_main, state.drafts])
    if cycle in SITES:
        data["price"] = price(bg, batch, primary, alt)
    # Independently verify the alternative at its correct causal position.
    source = batch.prompt_cache
    model = batch.model
    base = position(source)
    mx.synchronize()
    start = clock()
    cache = copy_cache(source)
    ids = mx.concatenate([state.next_main, alt])
    result = forward(bg, model, ids[None, :], cache)
    predicted = bg._greedy_targets(bg._logprobs(result[0][0])).tolist()
    candidates = alt.tolist()
    accepted = prefix(candidates, predicted)
    rollback(bg, model, cache, result, base, 4, accepted)
    mx.eval([c.state for c in cache])
    mx.synchronize()
    data.update(
        cost=[choose_ns, head_ns, clock() - start],
        alternative=candidates,
        verified=predicted[: accepted + 1],
    )
    if position(source) != base:
        raise RuntimeError("Shadow modified target position")
    return data


def measure(data, copied, ids, targets, accepted, emitted):
    import mlx.core as mx

    lps = data.pop("lps")
    raw = prefix(ids, targets)
    if len(targets) != len(ids) + 1 or accepted > raw:
        raise RuntimeError("Invalid accepted count")
    if "verified" in data and data["verified"][0] != targets[0]:
        raise RuntimeError("Different first target")
    if copied:
        data["kind"] = "copy"
    elif (
        accepted != raw
        or len(emitted) != accepted + 1
        or (data["distance"] and data["distance"] == accepted)
    ):
        data["kind"] = "forced"
    elif accepted == len(ids):
        data["kind"] = "full"
    else:
        if targets[accepted] != emitted[-1]:
            raise RuntimeError("Correction mismatch")
        lp = lps[accepted]
        token = targets[accepted]
        score = lp[token]
        tied = lp == score
        before = (lp > score) | (tied & (mx.arange(lp.size) < token))
        rank, ties, proposal = mx.stack(
            [mx.sum(before), mx.sum(tied), mx.argmax(lp)]
        ).tolist()
        if proposal != ids[accepted] or not rank or not ties:
            raise RuntimeError("Not a ranked greedy rejection")
        data.update(kind="reject", rank=rank + 1, tied=ties > 1)
        if (
            accepted == 0
            and "alternative" in data
            and ((data["alternative"][0] == token) != (rank == 1))
        ):
            raise RuntimeError("Wrong second choice")


def summarize(windows):
    from collections import Counter

    counts = Counter()
    hist = [[0] * (len(BINS) + 1) for _ in range(3)]
    gains = [0] * 4
    ties = [0] * 3
    costs, prices = [[] for _ in gains], []
    emitted = [x for row, _ in windows for x in row[-1]]
    shifted = 0
    start = 0
    for i, ((_, copied, ids, m, out), d) in enumerate(windows):
        kind = d["kind"]
        if i == len(windows) - 1 and not copied:
            kind = "terminal"
        counts[kind] += 1
        if m < len(ids) and kind != "reject":
            counts["excluded_rejects"] += 1
        if "price" in d:
            prices.append(dict(site=i, **d["price"]))
        if kind == "reject":
            hist[m][sum(d["rank"] > x for x in BINS)] += 1
            ties[m] += int(d["tied"])
        if "cost" in d:
            shifted += int(d["shift"] > 0)
            gain = 0
            if kind == "reject" and m == 0 and d["rank"] == 2:
                extra = d["verified"]
                end = min(len(emitted), start + (d["distance"] or 4))
                if prefix(extra, emitted[start:end]) != min(len(extra), end - start):
                    raise RuntimeError("Different verified continuation")
                gain = min(len(extra), end - start) - 1
            gains[gain] += 1
            costs[gain].append(d["cost"])
        start += len(out)
    return dict(
        hist=hist,
        shifted=shifted,
        ties=ties,
        counts=dict(counts),
        gains=gains,
        costs=costs,
        prices=prices,
    )
