"""Counterfactual shorter greedy MTP folds on detached combined-path caches."""

from collections import Counter
from contextvars import ContextVar
from copy import copy
from functools import wraps
import math
from random import Random
from time import perf_counter_ns as clock

from branch_replay import forward, prefix, rollback
from bulk_probe import compare
from gdn_probe import position, snapshot
from replay_cache import copy_cache

# 0..3 know how many steps to take without waiting. 4..6 pay the first
# one or two confidence reads, corresponding to widths 1, 2 and 3.
ARMS = tuple(range(7))
SKIPS = ("first", "prior", "copy", "boundary", "processor", "ending", "transition")


def schedule(site, reverse):
    order = list(ARMS)
    Random(728501 + site).shuffle(order)
    return order[::-1] if reverse else order


def depth(arm):
    if type(arm) is not int or arm not in ARMS:
        raise ValueError("Invalid width arm")
    return arm if arm < 4 else arm - 3


def wait_count(arm):
    return min(2, depth(arm)) if arm > 3 else 0


def watch(bg, active, live):
    draft = bg._chain_next_drafts
    sample = bg._sample_draft_with_logprobs
    monitor = ContextVar("replay_confidence", default=None)

    @wraps(sample)
    def score(sampler, lp):
        result = sample(sampler, lp)
        reads = monitor.get()
        if reads is not None and len(reads) < 2:
            import mlx.core as mx

            start = clock()
            value = float(mx.max(lp).item())
            reads.append((value, clock() - start))
        return result

    @wraps(draft)
    def capture(batch, state, hidden, committed, prev, *args, **kw):
        data = live.get()
        if active.get() is None or data is None or data[1] is None:
            return draft(batch, state, hidden, committed, prev, *args, **kw)
        if (
            kw.get("depth") is not None
            or kw.get("prepared_block") is not None
            or state.boundary_emit_pending
            or state.head_clone
            or not 1 <= committed.size <= 4
            or any(c.offset != state.hist_offset for c in state.mtp_cache)
        ):
            return draft(batch, state, hidden, committed, prev, *args, **kw)
        prior = data[1]
        before = data[0]["active"]
        record = (
            hidden,
            committed,
            state.hist_offset,
            copy_cache(state.mtp_cache),
            prior,
        )
        result = draft(batch, state, hidden, committed, prev, *args, **kw)
        if data[0]["active"] == before + 1:
            state._width_input = record
        return result

    bg._chain_next_drafts = capture
    bg._sample_draft_with_logprobs = score
    return monitor


def verified(mx, a, b, what):
    bits = compare(mx, a, b)
    if not all(bits):
        raise RuntimeError(
            f"{what} mismatch {[i for i, v in enumerate(bits) if not v][:12]}"
        )
    return len(bits)


def commit(bg, model, cache, result, pos, n, m):
    if m == n - 1 and result[2] is None:
        bg._clear_rollback(cache)
        if position(cache) != pos + n:
            raise RuntimeError("Unexpected fully accepted position")
    else:
        rollback(bg, model, cache, result, pos, n, m)


def decide(mx, bg, first, drafts):
    lp = bg._logprobs(first[0][0])
    target = bg._greedy_targets(lp)
    if not drafts.size:
        return lp, 0, target.tolist()
    ids = drafts.astype(mx.int32)
    same = (target[: ids.size] == ids).astype(mx.int32)
    count = mx.cumprod(same).sum().reshape(1)
    host = mx.concatenate([count, target, ids]).tolist()
    m = int(host[0])
    out = host[1 : ids.size + 2]
    if m != prefix(host[ids.size + 2 :], out):
        raise RuntimeError("Changed host decision")
    return lp, m, out[: m + 1]


def measure(bg, batch, state, site, scopes, monitor):
    import mlx.core as mx

    mixer, live, reverse = scopes
    entry = getattr(state, "_width_input", None)
    state._width_input = None
    if not site:
        return {"skip": "first"}
    if state.copy_drafts:
        return {"skip": "copy"}
    align = int(getattr(batch.model, "_omlx_mtp_commit_align", 0) or 0)
    dist = align - len(batch.tokens[0]) % align if align else 0
    if state.boundary_emit_pending or 0 < dist <= 8:
        return {"skip": "boundary"}
    if bg._live_processors(bg._proc_list(batch), 4):
        return {"skip": "processor"}
    if entry is None:
        return {"skip": "prior"}
    if (
        state.drafts.size != 3
        or len(state.draft_lps) != 3
        or state.head_clone
        or live.get() is not None
    ):
        raise RuntimeError("Expected a fresh ordinary draft")
    hidden, previous, hist, head_cache, prior = entry
    if (
        hist + previous.size != state.hist_offset
        or previous[-1].item() != state.next_main.item()
    ):
        raise RuntimeError("Wrong fold anchor")
    model = batch.model
    source = batch.prompt_cache
    base = position(source)
    offsets = [(c.offset, c._index_offset) for c in state.mtp_cache]
    expected_ids = mx.concatenate([state.next_main, state.drafts])
    confidence = [float(mx.max(lp).item()) for lp in state.draft_lps[:2]]
    if not all(math.isfinite(x) and x <= 0 for x in confidence):
        raise RuntimeError("Invalid proposal confidence")

    def fold(s, x, tokens, scores, n, reads=None):
        counter = dict(active=0, calls=0)
        a = live.set([counter, scores, n])
        b = monitor.set(reads)
        try:
            bg._chain_next_drafts(batch, s, x, tokens, None, depth=n)
        finally:
            monitor.reset(b)
            live.reset(a)
        if (
            counter != dict(active=int(bool(n)), calls=n)
            or len(s.draft_lps) != n
            or s.drafts.size != n
        ):
            raise RuntimeError("Draft coverage mismatch")

    def trial(arm, limit=3):
        d = depth(arm)
        cache = copy_cache(source)
        s = copy(state)
        s.mtp_cache = copy_cache(head_cache)
        s.hist_offset = hist
        mx.eval(hidden, prior, previous, [c.state for c in cache + s.mtp_cache])
        mx.synchronize()
        reads = []
        hc = dict(active=0, calls=0)
        with mixer(hc):
            begin = clock()
            fold(s, hidden, previous, prior, d, reads if arm > 3 else None)
            ids = mx.concatenate([s.next_main, s.drafts])
            original = [ids, *s.draft_lps]
            sent = clock()
            first = forward(bg, model, ids[None, :], cache)
            lp, m, out = decide(mx, bg, first, s.drafts)
            m = min(m, limit)
            out = out[: m + 1]
            decided = clock()
            bg._mtp_head_trim_to(s.mtp_cache, s.hist_offset)
            tokens = mx.array(out, dtype=mx.uint32)
            # A shorter verifier cannot see omitted rows. For a controlled
            # continuation all widths select from exactly the committed rows.
            next_prior = (
                lp
                if m == 3
                else mx.concatenate([lp[: m + 1]] + [lp[m : m + 1]] * (3 - m))
            )
            fold(s, first[1][:, : m + 1], tokens, next_prior, 3)
            commit(bg, model, cache, first, base, d + 1, m)
            folded = clock()
            following = mx.concatenate([tokens[-1:], s.drafts])
            second = forward(bg, model, following[None, :], cache)
            _, kept, next_out = decide(mx, bg, second, s.drafts)
            commit(bg, model, cache, second, base + 1 + m, 4, kept)
            mx.eval([c.state for c in cache])
            mx.synchronize()
            end = clock()
        count = 1 + int(d == 3)
        if hc != dict(active=count, calls=81 * count, down=81 * count):
            raise RuntimeError("Wrong mixer count")
        if [x for x, _ in reads] != confidence[: wait_count(arm)]:
            raise RuntimeError("Incorrect proposal confidence")
        if s.hist_offset != state.hist_offset + m + 1 or any(
            c.offset != s.hist_offset + 2 or c._index_offset != c.offset
            for c in s.mtp_cache
        ):
            raise RuntimeError("Changed committed head history")
        final = snapshot(mx, cache, second) + [
            s.drafts,
            *s.draft_lps,
            *(v for c in s.mtp_cache for v in c.state),
        ]
        if len(final) != 112:
            raise RuntimeError("Unexpected continuation layout")
        return dict(
            times=[
                sent - begin,
                decided - sent,
                folded - decided,
                end - folded,
                sum(t for _, t in reads),
            ],
            original=original,
            first=first[:2],
            final=final,
            m=m,
            out=out,
            following=next_out,
        )

    def proof(d, m):
        cache = copy_cache(source)
        hc = dict(active=0, calls=0)
        with mixer(hc):
            first = forward(bg, model, expected_ids[None, : d + 1], cache)
        commit(bg, model, cache, first, base, d + 1, m)
        return snapshot(mx, cache, first)

    order = schedule(site, reverse)
    results = {a: trial(a) for a in order}
    full = results[3]
    m = full["m"]
    matcher = copy(batch._matchers[0])
    if batch.max_tokens[0] - batch._num_tokens[0] <= m + 1 or any(
        matcher.advance(token) for token in full["out"]
    ):
        return {"skip": "ending"}
    refs = {m: full}
    for j in range(m):
        refs[j] = trial(3, limit=j)
    checks = Counter()
    for arm, v in results.items():
        d = depth(arm)
        j = min(m, d)
        ref = refs[j]
        if (
            v["out"] != full["out"][: j + 1]
            or v["m"] != j
            or v["following"] != ref["following"]
        ):
            raise RuntimeError(f"Different continuation at depth {d}, accepted {m}")
        checks["draft"] += verified(
            mx, [expected_ids[: d + 1], *state.draft_lps[:d]], v["original"], "Draft"
        )
        if arm != 3:
            checks["target"] += verified(
                mx, [x[:, : d + 1] for x in full["first"]], v["first"], f"Target {d}"
            )
            checks["follow"] += verified(
                mx, ref["final"], v["final"], f"Continuation {d}"
            )
    # Independent, untimed rollback proofs avoid a synchronization in timed chains.
    committed = {j: proof(3, j) for j in refs}
    for d in range(3):
        j = min(d, m)
        ref = committed[j]
        checks["commit"] += verified(
            mx,
            [ref[0][:, : d + 1], ref[1][:, : d + 1], *ref[2:]],
            proof(d, j),
            f"Commit {d}",
        )
    if position(source) != base or offsets != [
        (c.offset, c._index_offset) for c in state.mtp_cache
    ]:
        raise RuntimeError("Live caches advanced during replay")
    return dict(
        site=site,
        history=previous.size,
        accepted=m,
        confidence=[round(-v * 1000) for v in confidence],
        checks=dict(checks),
        order=order,
        times=[results[a]["times"] for a in order],
        out=full["out"],
    )


def finish(data, batch, state, emitted, accepted):
    if "skip" in data:
        return data
    if state.boundary_emit_pending or state.copy_drafts:
        return {"skip": "transition"}
    if state.drafts is None:
        return {"skip": "ending"}
    if accepted != data["accepted"] or emitted != data.pop("out"):
        raise RuntimeError(
            f"Different live acceptance at {data['site']} {accepted} vs {data['accepted']}"
        )
    return data


def summarize(windows):
    skips = Counter()
    items = []
    for i, (_, d) in enumerate(windows):
        if i == len(windows) - 1:
            skips["ending"] += 1
        elif "skip" in d:
            skips[d["skip"]] += 1
        else:
            items.append(d)
    return dict(skips=dict(skips), sites=items)
