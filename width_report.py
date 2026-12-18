"""Estimate shorter speculative windows on the recorded combined-worker starts."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import median

import branch_report
from branch_report import TRACE, ms, natural, percent, vector
from dispatch_report import request_summary
from joint_report import read
from read_report import coverage, reference
from rollback_report import BASE, require, validate
from width_probe import ARMS, SKIPS, depth, schedule, wait_count

CHECKS = dict(draft=19, target=12, follow=672, commit=312)
IDENTITY = {"site", "history", "accepted", "confidence", "checks"}
GRID = (-1, 0, 25, 50, 100, 200, 400, 800, 1600, 3200, 10**9)


def audit_site(d, reverse):
    require(
        set(d) == IDENTITY | {"order", "times"}
        and natural(d["site"])
        and natural(d["history"])
        and 1 <= d["history"] <= 4
        and natural(d["accepted"])
        and d["accepted"] <= 3
        and vector(d["confidence"], 2)
        and d["checks"] == CHECKS
        and all(natural(x) for x in d["checks"].values())
        and vector(d["order"], 7)
        and d["order"] == schedule(d["site"], reverse)
        and type(d["times"]) is list
        and len(d["times"]) == 7,
        "Invalid replay metadata",
    )
    by_arm = dict(zip(d["order"], d["times"], strict=True))
    for a, t in by_arm.items():
        require(
            vector(t, 5)
            and min(t[:4]) > 0
            and t[4] <= t[0]
            and (t[4] > 0) == bool(wait_count(a)),
            "Missing phase or invalid nested timer",
        )
    return [by_arm[a] for a in ARMS]


def audit(row, ref, reverse):
    label, key = ("widthflip", "6") if reverse else ("widthcost", "5")
    validate(row, ref, label, key, 0, ["bucket", "hc", "branch"])
    coverage(row, ("bucket", "hc"))
    b = row["branch"]
    require(
        row["hc"] == ref["hc"]
        and row["bucket"] == ref["bucket"]
        and set(b) == TRACE | {"width"}
        and all(
            type(b[k]) is type(ref["branch"][k]) and b[k] == ref["branch"][k]
            for k in TRACE
        ),
        "Changed combined trace",
    )
    w = b["width"]
    require(set(w) == {"skips", "sites"}, "Unknown width fields")
    skips, sites = w["skips"], w["sites"]
    require(
        set(skips) <= set(SKIPS)
        and all(natural(n) and n for n in skips.values())
        and skips.get("first") == skips.get("ending") == 1
        and type(sites) is list
        and len(sites) + sum(skips.values()) == row["cycles"]
        and len(sites) <= min(row["bucket"]["active"], row["hc"]["active"]),
        "Incomplete replay coverage",
    )
    times = [audit_site(s, reverse) for s in sites]
    indices = [s["site"] for s in sites]
    require(
        indices == sorted(set(indices))
        and all(0 < i < row["cycles"] - 1 for i in indices)
        and sum(s["accepted"] < 3 for s in sites) <= b["rejections"]
        and sum(s["accepted"] == 3 for s in sites) <= row["cycles"] - b["rejections"]
        and sum(1 + s["accepted"] for s in sites) <= b["queued"],
        "Invalid live starts",
    )
    for left, right in zip(sites, sites[1:]):
        if right["site"] == left["site"] + 1:
            require(
                right["history"] == left["accepted"] + 1, "Discontinuous committed fold"
            )
    return skips, sites, times


def match(ref, left, right):
    skips, sites, a = audit(left, ref, False)
    other, second, b = audit(right, ref, True)
    require(skips == other, "Changed selection")
    pairs = []
    for s, t, x, y in zip(sites, second, a, b, strict=True):
        require(all(s[k] == t[k] for k in IDENTITY), "Different starts")
        pairs.append((s["accepted"], s["confidence"], x, y))
    return skips, pairs


def cost(table, a):
    return sum(table[a][:4])


def delta(site, arm, rate, order=None):
    # Seconds added for this choice, including replacement of any lost tokens.
    m, _, x, y = site

    def extra(t):
        return cost(t, arm) - cost(t, 3)

    ns = (extra(x) + extra(y)) / 2 if order is None else extra((x, y)[order])
    return ns * 1e-9 + max(0, m - depth(arm)) / rate


def decide(score, thresholds):
    if thresholds is None:
        return 3
    if score[0] > thresholds[0]:
        return 4
    return 5 if score[1] > thresholds[1] else 6


def fit(tasks, *, force=False, free=False):
    # Only training requests. The incumbent wins ties; every active policy
    # pays for its score barriers even when it chooses three proposals.
    rows = [
        (s[1], [delta(s, a, r["t"]) for a in ((1, 2, 3) if free else (4, 5, 6))])
        for r, sites in tasks
        for s in sites
    ]
    best, policy = (float("inf") if force else 0), None
    for p in product(GRID, repeat=2):
        loss = sum(ds[decide(c, p) - 4] for c, ds in rows)
        if loss < best:
            best, policy = loss, p
    return policy


def estimate(tasks, pick, *, order=None):
    by_task = {}
    seconds = wall = lengthy = long_wall = 0
    choices = Counter()
    lost = 0
    for r, sites in tasks:
        rate = r["t"]
        extra = 0
        for s in sites:
            a = pick(s, rate, r["name"])
            choices[a] += 1
            lost += max(0, s[0] - depth(a))
            extra += delta(s, a, rate, order)
        base = r["branch"]["queued"] / rate
        require(base + extra > 0, "Nonpositive projected cost")
        by_task[r["name"]] = base / (base + extra) - 1
        seconds += extra
        wall += r["wall"]
        if r["name"] in ("relay", "ledger", "ice"):
            lengthy += extra
            long_wall += r["wall"]
    return dict(
        median_pct=percent(median(by_task.values())),
        wall_saved_pct=percent(-seconds / wall),
        long_answer_saved_pct=percent(-lengthy / long_wall) if long_wall else None,
        change_ms=round(seconds * 1e3, 3),
        lost=lost,
        arms=dict(choices),
        task_pct={k: percent(v) for k, v in by_task.items()},
    )


def oracle(s, rate, *, order=None, keep=False, arms=range(4)):
    return min(
        (a for a in arms if not keep or depth(a) >= s[0]),
        key=lambda a: delta(s, a, rate, order),
    )


def robust(tasks):
    # A shared price for each proposed arm and accepted count. This keeps a
    # single slow launch from deciding which window should shrink in hindsight.
    groups = {
        m: [s for _, sites in tasks for s in sites if s[0] == m] for m in range(4)
    }
    prices = {
        m: [median(cost(t, a) - cost(t, 3) for s in sites for t in s[2:]) for a in ARMS]
        for m, sites in groups.items()
        if sites
    }

    def reprice(s):
        m, confidence, _, _ = s
        values = [[ns, 0, 0, 0] for ns in prices[m]]
        return m, confidence, values, values

    return [(r, [reprice(s) for s in sites]) for r, sites in tasks]


def prices(tasks):
    sites = [s for _, group in tasks for s in group]
    require(bool(sites), "No measured starts")
    timings = {}
    for a in ARMS:

        def pair(s, fn):
            return (fn(s[2][a]) + fn(s[3][a])) / 2

        timings[a] = dict(
            decision_ms=ms(median(pair(s, lambda t: sum(t[:2])) for s in sites)),
            chain_ms=ms(median(pair(s, lambda t: sum(t[:4])) for s in sites)),
            wait_ms=ms(median(pair(s, lambda t: t[4]) for s in sites)),
            vs_three_ms=ms(
                median(
                    pair(s, lambda t: sum(t[:4])) - (cost(s[2], 3) + cost(s[3], 3)) / 2
                    for s in sites
                )
            ),
        )

    def held_out(force=False, free=False, pool=False):
        thresholds = {}
        for r, _ in tasks:
            training = [task for task in tasks if task[0]["name"] != r["name"]]
            thresholds[r["name"]] = fit(
                robust(training) if pool else training, force=force, free=free
            )

        def policy(s, _, name):
            arm = decide(s[1], thresholds[name])
            return depth(arm) if free else arm

        return dict(thresholds=thresholds, **estimate(tasks, policy))

    paid = held_out(force=True)
    fitted = paid["thresholds"]
    pooled = robust(tasks)
    by_m = {}
    for m in range(4):
        eligible = [s for s in sites if s[0] == m]
        if eligible:
            by_m[m] = dict(
                count=len(eligible),
                change_ms=[
                    ms(
                        median(
                            (
                                cost(s[2], a)
                                - cost(s[2], 3)
                                + cost(s[3], a)
                                - cost(s[3], 3)
                            )
                            / 2
                            for s in eligible
                        )
                    )
                    for a in ARMS
                ],
            )
    return dict(
        timings=timings,
        by_accepted=by_m,
        fixed={a: estimate(tasks, lambda s, t, k: a) for a in ARMS},
        perfect=estimate(tasks, lambda s, t, k: oracle(s, t)),
        same_progress=estimate(tasks, lambda s, t, k: oracle(s, t, keep=True)),
        first_paid=estimate(tasks, lambda s, t, k: oracle(s, t, arms=(3, 4, 5, 6))),
        exact_width=estimate(tasks, lambda s, t, k: s[0]),
        cross_order=[
            estimate(tasks, lambda s, t, k: oracle(s, t, order=1 - i), order=i)
            for i in (0, 1)
        ],
        pooled_best=estimate(pooled, lambda s, t, k: oracle(s, t)),
        pooled_paid=estimate(pooled, lambda s, t, k: oracle(s, t, arms=(3, 4, 5, 6))),
        pooled_active=estimate(pooled, lambda s, t, k: oracle(s, t, arms=(4, 5, 6))),
        rule_by_order=[
            estimate(tasks, lambda s, t, name: decide(s[1], fitted[name]), order=i)
            for i in (0, 1)
        ],
        noisy_chains=[
            sum(cost(s[i], a) > 45_000_000 for s in sites for a in ARMS) for i in (2, 3)
        ],
        order_best=[
            estimate(tasks, lambda s, t, k: oracle(s, t, order=i), order=i)
            for i in (0, 1)
        ],
        first_zero=[sum(s[0] == m and s[1][0] == 0 for s in sites) for m in range(4)],
        leave_one_out=held_out(),
        always_read=paid,
        stable_fit=held_out(force=True, pool=True),
        free_scores=held_out(free=True),
    )


def required(pairs, extended):
    """Constant saving per eligible target with prompt and token counts fixed."""

    def rate(seconds):
        return median(
            o["g"] / (o["g"] / o["t"] - seconds * o["hc"]["active"]) / a["t"]
            for a, o in pairs
        )

    long = [(a, o) for a, o in pairs if a["name"] in extended]
    require(long and all(o["hc"]["active"] > 0 for a, o in pairs), "Inactive control")
    lo = 0
    hi = min(o["g"] / o["t"] / o["hc"]["active"] for a, o in pairs) * 0.999
    require(rate(hi) >= 1.25, "No feasible decode estimate")
    for _ in range(50):
        mid = (lo + hi) / 2
        if rate(mid) < 1.25:
            lo = mid
        else:
            hi = mid
    wall = sum(o["wall"] - 0.85 * a["wall"] for a, o in long)
    count = sum(o["hc"]["active"] for a, o in long)
    return dict(
        pairs=len(pairs),
        long=len(long),
        current_pct=percent(rate(0) - 1),
        decode_ms=round(1000 * hi, 4),
        long_ms=round(1000 * wall / count, 4),
        long_s=round(wall, 4),
        long_calls=count,
    )


def gaps():
    import bucket_cases
    import overlap_cases
    import launch_report
    import read_report

    out = {}
    for label, key, screen, extended in (
        ("bucketlive", "O", launch_report.live, bucket_cases.EXTENDED),
        ("routepair", "2", read_report.live, overlap_cases.EXTENDED),
    ):
        rows = read(BASE, label)
        screen(rows)
        by = {}
        for r in rows:
            if r["greedy"] and r["name"] != "setup":
                by.setdefault((r["name"], r["rep"]), {})[r["k"]] = r
        require(len(by) == 12, "Unexpected greedy pair count")
        out[label] = required([(d["a"], d[key]) for d in by.values()], extended)
    return out


def analyze(directory):
    stock = tuple(branch_report.read(BASE))
    branch_report.analyze(*stock)
    refs = read(BASE, "combinedtrace")
    combined = reference(refs, stock[0])
    orders = [read(directory, x) for x in ("widthcost", "widthflip")]
    tasks = []
    skips = Counter()
    for ref, a, b in zip(refs, *orders, strict=True):
        skip, pairs = match(ref, a, b)
        skips.update(skip)
        tasks.append((ref, pairs))
    n = sum(len(sites) for _, sites in tasks)
    return dict(
        required=gaps(),
        combined=combined,
        diagnostics=[request_summary(rows) for rows in orders],
        sites=n,
        skips=dict(skips),
        per_task={r["name"]: len(sites) for r, sites in tasks},
        checked_arrays={k: 2 * n * x for k, x in CHECKS.items()},
        **prices(tasks),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BASE)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
