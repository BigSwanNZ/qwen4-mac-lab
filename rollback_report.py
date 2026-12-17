"""Recompute dependent verifier and head costs from the diagnostic suites."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from benchmark import jobs
from cases import reuse_jobs
from experiments import read
from gdn_probe import STARTS, schedule
from latency_probe import FIELDS, MODES, order
from head_cost import plan
from reuse_report import validate_request

BASE = Path(__file__).resolve().parent / "evidence"
META = set(
    "suite k rep name n greedy think p g rea finish cycles policy case_sha256 checkpoint_index cached comparable_sha256 t wall ttft".split()
)
DYNAMIC = {"suite", "k", "rep", "t", "wall", "ttft"}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def validate(row, reference, suite, k, rep, extra):
    keys = META | set(extra)
    if "ok" in reference:
        keys.add("ok")
    require(
        set(row) == keys and (row["suite"], row["k"], row["rep"]) == (suite, k, rep),
        "Unexpected request or fields",
    )
    for key in keys - set(extra) - DYNAMIC:
        require(
            type(row[key]) is type(reference[key]) and row[key] == reference[key],
            "Changed workload, score or output",
        )
    require(
        type(row["rep"]) is int
        and all(
            type(x) in (int, float) and x > 0 and math.isfinite(x)
            for x in (row["t"], row["wall"], row["ttft"])
        )
        and row["ttft"] < row["wall"],
        "Invalid timing",
    )


def capture(cycle, replay):
    require(set(replay) == {"proofs", "timings"}, "Unexpected snapshot fields")
    expected = [
        [a, mode, 208]
        for a in range(4)
        for mode in (("eager", "ready") if a < 3 else ("eager",))
    ]
    require(
        replay["proofs"] == expected
        and all(type(a) is int and type(n) is int for a, m, n in replay["proofs"]),
        "Incomplete bit checks",
    )
    times = {}
    for key, item in zip(schedule(cycle), replay["timings"], strict=True):
        rep, a, m, x, y = item
        require(
            (rep, a, m) == key
            and all(type(v) is int for v in (rep, a, x, y))
            and min(x, y) > 0,
            "Missing, misordered or invalid replay",
        )
        times[key] = [x / 1e6, y / 1e6, (x + y) / 1e6]
    return times


def measure_gdn(row):
    groups = defaultdict(list)
    count = Counter()
    samples = []
    require(len(row["records"]) == row["cycles"], "Missing live cycles")
    for cycle, r in enumerate(row["records"]):
        keys = {"cycle", "width", "accepted", "copy", "deferred", "resolved"}
        require(
            all(type(r[k]) is int for k in keys - {"copy"}) and type(r["copy"]) is bool,
            "Invalid live count",
        )
        copied = r["copy"]
        width = r["width"]
        a = r["accepted"]
        require(
            cycle == r["cycle"] and width == (7 if copied else 3) and 0 <= a <= width,
            "Bad draft width or acceptance",
        )
        require(
            r["deferred"] == 30 and r["resolved"] == 30 * int(a < width),
            "Inconsistent GDN activation",
        )
        if not copied:
            count[a] += 1
        i = len(samples)
        if not copied and i < len(STARTS) and cycle >= STARTS[i]:
            require(set(r) == keys | {"replay"}, "Missing replay")
            samples.append(cycle)
            times = capture(cycle, r["replay"])
            for (rep, keep, mode), values in times.items():
                stock = times[rep, keep, "stock"]
                groups[keep, mode].append(
                    values
                    if mode == "stock"
                    else [x - y for x, y in zip(values, stock)]
                )
        else:
            require(
                set(r) == keys | {"host_ns"}
                and type(r["host_ns"]) is int
                and r["host_ns"] > 0,
                "Unexpected capture or missing clock",
            )
    require(len(samples) == len(STARTS), "Missing snapshots")
    # Match by snapshot, accepted prefix and repetition before taking medians.
    results = {
        (a, m): [median(axis) for axis in zip(*seq)] for (a, m), seq in groups.items()
    }
    mix = {}
    for mode in ("eager", "ready"):
        mix[mode] = round(
            sum(count[a] * results.get((a, mode), [0, 0, 0])[2] for a in range(4))
            / sum(count.values()),
            4,
        )
    return dict(
        captured=samples,
        head=[count[i] for i in range(4)],
        copy=row["cycles"] - sum(count.values()),
        deltas_ms=mix,
        prefix_ms={
            str(a): {
                m: [round(n, 4) for n in v]
                for (j, m), v in sorted(results.items())
                if j == a
            }
            for a in range(4)
        },
    )


def windows(row, live, mode):
    require(row["mode"] == mode, "Wrong synchronization arm")
    result = []
    for r, seq in zip(live, row["windows"], strict=True):
        require(all(type(t) is int and t >= 0 for t in seq), "Invalid timing field")
        w = dict(zip(FIELDS, seq, strict=True))
        require(
            all(r[k] == w[k] for k in ("cycle", "copy", "width", "accepted")),
            "Changed draft trajectory",
        )
        require(
            w["boundary"] in (0, 1) and bool(w["gap"]) == bool(w["cycle"]),
            "Bad boundary or cycle spacing",
        )
        require(
            (w["entry"] > 0) == (mode in ("entry", "split"))
            and (w["materialize"] > 0) == (mode == "split")
            and (not w["dispatch"] or mode == "dispatch"),
            "Unexpected barrier",
        )
        require(
            w["backbone"] >= w["build"] + w["materialize"]
            and w["build"] > 0
            and w["head"] >= w["dispatch"]
            and min(w["head"], w["sample"], w["cache"]) > 0,
            "Missing stage",
        )
        w["other"] = w["elapsed"] - sum(
            w[k] for k in ("entry", "head", "backbone", "sample", "cache")
        )
        require(w["other"] >= 0, "Repeated timing")
        w["span"] = w["gap"] + w["elapsed"]
        result.append(w)
    require(
        sum(w["span"] for w in result) < row["wall"] * 1e9, "Cycle time exceeds request"
    )
    require(
        sum(w["boundary"] for w in result) == (1 if row["name"] == "context390" else 0),
        "Unexpected boundary count",
    )
    if mode == "dispatch":
        for w, nxt in zip(result, result[1:]):
            require(
                bool(w["dispatch"]) != bool(nxt["copy"]) or w["boundary"],
                "Missing draft synchronization",
            )
    return result


def summary(gdn, latency):
    tasks = list(reuse_jobs(jobs))
    references = read("moe-reuse-0")
    by_task = {}
    totals = Counter()
    for row, ref, job in zip(gdn, references, tasks, strict=True):
        validate_request(ref, 0, job)
        validate(row, ref, "gdn", "D", 0, ("records",))
        by_task[row["name"]] = measure_gdn(row)
        for r in row["records"]:
            totals.update(
                cycles=1,
                partial=int(r["accepted"] < r["width"]),
                deferred=r["deferred"],
                resolved=r["resolved"],
            )
            if "replay" in r:
                replay = r["replay"]
                totals.update(
                    snapshots=1,
                    timed=len(replay["timings"]),
                    checks=len(replay["proofs"]),
                    arrays=sum(p[2] for p in replay["proofs"]),
                )
    requested = [
        (rep, i, m)
        for rep in range(2)
        for i in range(len(tasks))
        for m in order(i, rep)
    ]
    signals = defaultdict(list)
    rates = defaultdict(dict)
    for row, (rep, i, m) in zip(latency, requested, strict=True):
        validate(row, references[i], "latency", "L", rep, ("mode", "windows"))
        name = row["name"]
        seq = windows(row, gdn[i]["records"], m)
        totals.update(
            requests=1, windows=len(seq), extra_forwards=sum(w["boundary"] for w in seq)
        )
        signals[name, m].extend(seq)
        rates[name, rep][m] = row["t"]
    stages = {}
    for (name, m), seq in signals.items():
        part = stages.setdefault(name, {})
        part[m] = {
            k: round(mean(w[k] for w in seq) / 1e6, 4)
            for k in (*FIELDS[4:-1], "other", "span")
        }
    observed = {}
    for name in by_task:
        runs = [r for r in latency if r["name"] == name and r["mode"] == "async"]
        observed[name] = dict(
            ttft=[r["ttft"] for r in runs],
            rate=[r["t"] for r in runs],
            wall=[round(r["wall"], 4) for r in runs],
        )
    return dict(
        totals=dict(totals),
        gdn=by_task,
        cycle_ms=stages,
        async_requests=observed,
        barrier_rate_pct={
            m: round(
                100 * (median(case[m] / case["async"] for case in rates.values()) - 1),
                3,
            )
            for m in MODES[1:]
        },
    )


def head_budget(gdn, rows):
    references = read("moe-reuse-0")
    attempts = [(i, m, r) for i in range(len(references)) for m, r in plan()]
    cases = defaultdict(dict)
    for row, (i, mode, rep) in zip(rows, attempts, strict=True):
        validate(
            row,
            references[i],
            "ceiling",
            "U",
            rep,
            ("mode", "calls", "reused", "verified_rows", "matched"),
        )
        records = gdn[i]["records"]
        require(
            row["mode"] == mode
            and row["matched"] is True
            and all(type(row[k]) is int for k in ("calls", "reused", "verified_rows")),
            "Invalid head cost arm",
        )
        require(
            row["calls"] == row["cycles"] + int(row["name"] == "context390")
            and row["reused"] == (row["calls"] if mode == "ready" else 0)
            and row["verified_rows"] == sum(r["width"] + 1 for r in records),
            "Changed draft count, boundary or input size",
        )
        if mode != "capture":
            cases[row["name"], rep][mode] = row

    def budget(pairs):
        left = [pair["stock"] for pair in pairs]
        right = [pair["ready"] for pair in pairs]
        ratios = [b["t"] / a["t"] for a, b in zip(left, right)]

        def arm(group):
            return dict(
                ttft=median(r["ttft"] for r in group),
                rate=round(median(r["t"] for r in group), 3),
                wall=round(sum(r["wall"] for r in group), 4),
            )

        return dict(
            pairs=len(pairs),
            stock=arm(left),
            ready=arm(right),
            rate_pct=round(100 * (median(ratios) - 1), 3),
            wall_saved_pct=round(
                100
                * (1 - sum(b["wall"] for b in right) / sum(a["wall"] for a in left)),
                3,
            ),
            head_ms_per_cycle=round(
                median(
                    1000 * a["g"] * (1 / a["t"] - 1 / b["t"]) / a["cycles"]
                    for a, b in zip(left, right)
                ),
                4,
            ),
        )

    return {
        "all": budget(list(cases.values())),
        **{
            r["name"]: budget(
                [p for (name, _), p in cases.items() if name == r["name"]]
            )
            for r in references
        },
    }


def analyze(folder):
    def load(name):
        return [
            json.loads(line)
            for line in (folder / (name + ".ndjson")).read_text().splitlines()
        ]

    gdn = load("gdn")
    result = summary(gdn, load("latency"))
    result["precomputed_proposals"] = head_budget(gdn, load("ceiling"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=BASE)
    print(json.dumps(analyze(parser.parse_args().folder), indent=2))
