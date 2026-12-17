"""Verify paired expert replays and recompute latency ratios without MLX."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
from statistics import median

from benchmark import INDEX, jobs
from cases import reuse_jobs, pair_jobs
from compare import digest, audit, compare
from expert_path import MODE, check
from experiments import split, sample_summary
from reuse_probe import REPEATS, STARTS, SCHEDULES


def validate_request(row, run, job):
    task, limit, answer = job
    natural = task[0] == "racks"
    if (
        row["suite"] != "reuse"
        or row["k"] != "p"
        or row["name"] != task[0]
        or type(row["rep"]) is not int
        or row["rep"] != run
        or row["case_sha256"] != digest(task)
        or row["checkpoint_index"] != INDEX
        or row["n"] != limit
        or row["think"] is not False
        or row["greedy"] is not True
        or row["policy"] is not None
        or row["cached"] != 0
        or not re.fullmatch("[a-f0-9]{64}", row["comparable_sha256"])
        or row["finish"] != ("stop" if natural else "length")
        or not 0 < row["g"] <= limit
        or (not natural and row["g"] != limit)
        or row["p"] <= 0
        or type(row["cycles"]) is not int
        or (answer is not None and row.get("ok") is not True)
        or len(row["records"]) != len(STARTS)
    ):
        raise ValueError("Incomplete or mismatched workload")


def validate_capture(record, run):
    hist = record["occurrences"]
    if (
        record["run"] != run
        or record["layers"] != 40
        or record["maps"] != 120
        or (run == 3 and record.get("checked_bindings") != 120)
        or record["exact"] is not True
        or len(hist) != 4
        or any(type(v) is not int or v < 0 for v in hist)
        or sum(k * n for k, n in enumerate(hist, 1)) != 40 * 32
    ):
        raise ValueError("Missing maps, verification or expert counts")
    rng = random.Random(10423 + record["cycle"] + 1009 * run)
    expected = []
    for rep in range(-2, REPEATS):
        order = SCHEDULES[run].copy()
        rng.shuffle(order)
        if rep >= 0:
            expected.extend((s, k, rep) for s, k in order)
    times = defaultdict(list)
    values = record["measurements"]
    if len(values) != len(expected):
        raise ValueError("Missing or duplicated measurement")
    for (scope, label, rep, ms), key in zip(values, expected):
        if (
            (scope, label, rep) != key
            or type(rep) is not int
            or type(ms) not in (float, int)
            or not math.isfinite(ms)
            or ms <= 0
        ):
            raise ValueError("Unexpected replay order or timing")
        times[scope, label].append(ms)
    return times


def summary(rows, run):
    if len(rows) != 4:
        raise ValueError("Expected four requests per worker")
    latencies = defaultdict(list)
    pairs = defaultdict(list)
    histogram = Counter()
    cases = {}
    for row, job in zip(rows, reuse_jobs(jobs)):
        validate_request(row, run, job)
        name = row["name"]
        per_case = defaultdict(list)
        last = -1
        for start, record in zip(STARTS, row["records"]):
            cycle = record["cycle"]
            if (
                type(cycle) is not int
                or not max(last + 1, start) <= cycle < row["cycles"]
            ):
                raise ValueError("Missing or out-of-order capture")
            last = cycle
            times = validate_capture(record, run)
            histogram.update(dict(enumerate(record["occurrences"], 1)))
            for (scope, label), values in times.items():
                tag = scope + "/" + label
                latencies[tag].extend(values)
                if scope != "map":
                    ratios = [v / b for v, b in zip(values, times[scope, "stock"])]
                    pairs[tag].append(median(ratios))
                    if scope == "full":
                        per_case[label].append(median(ratios))
        cases[name] = {
            label: round(100 * (median(seq) - 1), 3) for label, seq in per_case.items()
        }
    results = {}
    for tag, seq in sorted(latencies.items()):
        result = dict(ms=round(median(seq), 5), samples=len(seq))
        if tag in pairs:
            ratios = pairs[tag]
            result.update(
                time_change_pct=round(100 * (median(ratios) - 1), 3),
                wins=sum(x < 1 for x in ratios),
            )
        results[tag] = result
    return dict(
        counts=sorted(histogram.items()),
        repeated_pct=round(
            100
            * (1 - sum(histogram.values()) / sum(k * v for k, v in histogram.items())),
            3,
        ),
        checked_arrays=sum(len(v) for v in latencies.values()) * 40,
        full_by_case=cases,
        timings=results,
    )


def signature(row):
    # Only stock outputs leave the worker. Check deterministic repeatability
    # independently of candidate intermediate and output activation checks.
    return (
        *(row[k] for k in ("p", "g", "cycles", "comparable_sha256", "finish")),
        [(r["cycle"], r["occurrences"]) for r in row["records"]],
    )


def proof_summary(rows):
    expected = {"zh": 69, "context71": 1994, "context390": 10607}
    totals = Counter()
    for row in rows:
        if (
            row["k"] != "P"
            or row["suite"] != "proof"
            or row["prompt"] != expected.pop(row["name"], None)
        ):
            raise ValueError("Wrong verifier proof inputs")
        probes = row["probes"]
        check(probes)
        for r in probes:
            totals.update(
                {k: r[k] for k in ("hits", "arrays", "offset_pairs", "rollback_arrays")}
            )
            totals["snapshots"] += 1
    if expected:
        raise ValueError("Missing proof request")
    return dict(totals)


def request_summary(known, fresh, draws):
    for r in known + fresh + draws:
        if (
            r["k"] not in {"a", "P"}
            or (r["k"] == "P" and r.get("expert_kernel") != MODE)
            or (r["k"] == "a" and r.get("expert_kernel") is not None)
            or any(key in r for key in ("trace", "records", "probes"))
            or not math.isfinite(r["wall"])
            or r["wall"] <= 0
        ):
            raise ValueError("Mismatched or instrumented timing worker")
    audit(known, "a", "P")
    if compare(fresh, "a", "P")["suite"] != "paircheck":
        raise ValueError("Wrong fresh cases")
    order = [
        (rep, task[0], k)
        for rep in (0, 1)
        for j, (task, _) in enumerate(pair_jobs())
        for k in ("aP" if (rep + j) % 2 == 0 else "Pa")
    ]
    if [(r["rep"], r["name"], r["k"]) for r in fresh] != order:
        raise ValueError("Unbalanced held-out order")
    data = {}
    for suite in ("held", "quality", "complete", "context", "paircheck"):
        group = [r for r in known + fresh if r["suite"] == suite]
        evidence = compare(group, "a", "P")
        data[suite] = dict(
            **split(group, "a", "P"),
            mismatches=evidence["mismatches"],
            new_errors=evidence["new_errors"],
            per_task={
                name: split(group, "a", "P", lambda r: r["name"] == name)
                for name in sorted({r["name"] for r in group})
            },
        )
    for k in range(2):
        data[f"fresh_pass_{k}"] = split(fresh, "a", "P", lambda r: r["rep"] == k)
    data["sample"] = sample_summary(draws, "aP")
    for key, stats in data["sample"].items():
        stats["ttft"] = median(r["ttft"] for r in draws if r["k"] == key)
    return data


def evaluate(directory):
    def read(name):
        return list(
            map(json.loads, (directory / f"moe-{name}.ndjson").read_text().splitlines())
        )

    reports = []
    base = None
    for run in range(len(SCHEDULES)):
        rows = read(f"reuse-{run}")
        reports.append(summary(rows, run))
        signatures = list(map(signature, rows))
        if base is not None and signatures != base:
            raise ValueError("Request or route histogram changed between workers")
        base = signatures
    return dict(
        replays=reports,
        proof=proof_summary(read("pair-proof")),
        requests=request_summary(
            read("pair-audit"), read("pair-fresh"), read("pair-sample")
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir", type=Path, default=Path(__file__).resolve().parent / "evidence"
    )
    print(json.dumps(evaluate(parser.parse_args().dir), indent=2))
