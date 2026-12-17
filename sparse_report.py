"""Validate the masked attention experiments without importing MLX."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from benchmark import INDEX
from cases import cold_document, longjob, sparse_jobs
from compare import compare, digest, check_grouped
from experiments import sample_summary, split, read
from prefill_report import steps
from rollback_report import META, require, validate
from sparse_probe import LENGTHS, STRESS_STARTS
from sparse_replay import ARMS, STAGES, order
from sparse_kernels import layout

ROOT = Path(__file__).resolve().parent / "evidence"
TOKENS = {70: 1956, 76: 2118, 390: 10596, 1200: 32466, 2400: 64866, 395: 10731}


def times(rows, w, arms, dependent):
    by = defaultdict(list)
    for seq, key in zip(rows, order(w, arms), strict=True):
        rep, arm, *values = seq
        require(
            (rep, arm) == key
            and type(rep) is int
            and len(values) == (2 if dependent else 1)
            and all(type(t) is int and t > 0 for t in values),
            "Invalid replay order or timer",
        )
        by[arm].append(sum(values) / 1e6)
    if dependent:
        stock = by["stock"]
        return {
            k: round(
                median(x if k == "stock" else (v - b for v, b in zip(x, stock))), 4
            )
            for k, x in by.items()
        }
    return {k: round(median(x), 4) for k, x in by.items()}


def replay_stats(width, r, total):
    require(
        set(r) == {"accepted", "proof", "overlap", "ops", "dependent"}
        and r["accepted"] == width - 2,
        "Changed rollback case",
    )
    require(
        r["proof"] == [[arm, 208, width * 30] for arm in ARMS[1:]]
        and all(type(n) is int and type(m) is int for _, n, m in r["proof"]),
        "Incomplete proof",
    )
    common, unique = r["overlap"]
    population = 512 * width * 10
    require(
        all(type(k) is int for k in (common, unique))
        and 0 <= common <= population // 2
        and 5120 <= unique <= population - common,
        "Inconsistent mask overlap",
    )
    total.update(
        captures=1,
        proofs=len(r["proof"]),
        states=sum(n for _, n, _ in r["proof"]),
        sparse_arrays=sum(n for _, _, n in r["proof"]),
        stages=len(r["ops"]),
        forwards=len(r["dependent"]),
    )
    return dict(
        pair_overlap_pct=round(200 * common / population, 2),
        unique_pct=round(100 * unique / population, 2),
        isolated_ms=times(r["ops"], width, STAGES, False),
        dependent_ms=times(r["dependent"], width, ARMS, True),
    )


def trajectory(row, total):
    calls = Counter()
    sampled = {}
    offset = row["p"] + 1
    require(len(row["trace"]) == row["cycles"] > 0, "Missing live cycles")
    for i, record in enumerate(row["trace"]):
        fields = {"cycle", "copy", "calls", "accepted", "end"}
        if row["suite"] == "sparseedge" and i == 0:
            fields.add("stress")
            expected = [
                [n, w, t, w]
                for n in STRESS_STARTS
                for w in (4, 8)
                for t in ("tied", "steps")
            ]
            stress = record.get("stress", [])
            require(
                [x[:4] for x in stress] == expected
                and all(
                    len(x) == 5
                    and len(x[4]) == 3
                    and all(type(n) is int and n > 0 for n in x[4])
                    for x in stress
                ),
                "Missing tie or tail tests",
            )
            total.update(stress_rows=sum(e[-1] for e in expected))
        require(
            set(record) == fields
            and type(record["cycle"]) is int
            and record["cycle"] == i
            and type(record["copy"]) is bool
            and len(record["calls"]) in (1, 2),
            "Incomplete cycle",
        )
        a = record["accepted"]
        w = 8 if record["copy"] else 4
        require(type(a) is int and 0 <= a < w, "Invalid commit size")
        for j, f in enumerate(record["calls"]):
            width = 1 if j else w
            require(
                type(f["width"]) is int
                and f["width"] == width
                and type(f["offset"]) is int
                and f["offset"] == offset,
                "Changed cache offset or window",
            )
            dense = offset + width < 2052
            require(dense or offset >= 2051, "Unexpected crossover window")
            path = dict(layers=10)
            if dense or j:
                path["fused"] = 10
            else:
                path["masked"] = 10
            if not dense:
                path.update(selection=10 * width, aligned=10 * width, read=10 * width)
            require(
                f["path"] == path and all(type(x) is int for x in f["path"].values()),
                "Unexpected QSA implementation",
            )
            fields = {"width", "offset", "path"}
            if not dense and i > 0 and not j and w not in sampled:
                require("replay" in f, "Missing dependent replay")
                fields.add("replay")
                sampled[w] = replay_stats(w, f["replay"], total)
            require(set(f) == fields, "Extra call fields or replay")
            calls[width] += 1
            total.update(
                target_calls=1,
                sparse_rows=0 if dense else 10 * width,
                dense_layers=10 if dense else 0,
            )
            offset += 1 if j else a + 1
        require(record["end"] == offset, "Unverified rollback position")
    require(
        offset == row["p"] + row["g"] - int(row["finish"] == "length"),
        "Unaccounted emitted tokens",
    )
    require(
        set(sampled) == (set() if row["p"] < 2051 else {4, 8}),
        "Missing proposal source",
    )
    require(calls[1] == int(row["name"] == "context390"), "Unexpected boundary count")
    return dict(windows=dict(calls), samples=sampled)


def diagnostics(controls, traces, edge):
    totals = Counter()
    cases = {}
    oracle = {
        r["name"]: r for r in read("prefill-cold") if r["k"] == "a" and r["rep"] == 0
    }
    for count, base, trial in zip(LENGTHS, controls, traces, strict=True):
        task, _ = cold_document(count)
        require(
            (
                base["name"],
                base["p"],
                base["g"],
                base["n"],
                base["case_sha256"],
                base["checkpoint_index"],
            )
            == (task[0], TOKENS[count], 80, 192, digest(task), INDEX)
            and base["greedy"] is True
            and base["think"] is False
            and base["policy"] is None
            and base["ok"] is True
            and base["cached"] == 0
            and base["finish"] == "stop"
            and base["steps"] == steps("a", base["p"]),
            "Invalid cold reference",
        )
        require(
            len(base["comparable_sha256"]) == 64
            and all(x in "0123456789abcdef" for x in base["comparable_sha256"]),
            "Invalid output digest",
        )
        if task[0] in oracle:
            require(
                oracle[task[0]]["comparable_sha256"] == base["comparable_sha256"],
                "Reference digest mismatch",
            )
        validate(base, base, "sparsebase", "a", 0, ("steps",))
        validate(trial, base, "sparse", "S", 0, ("steps", "trace"))
        require(trial["steps"] == base["steps"], "Different prefill steps")
        cases[task[0]] = dict(
            prompt=base["p"],
            ttft=base["ttft"],
            rate=base["t"],
            wall=round(base["wall"], 4),
            **trajectory(trial, totals),
        )
    require(len(edge) == 1, "Missing live boundary control")
    ref = next(r for r in read("moe-reuse-0") if r["name"] == "context390")
    require(
        ref["case_sha256"] == digest(longjob(390))
        and edge[0]["steps"] == steps("a", ref["p"]),
        "Different boundary job",
    )
    validate(edge[0], ref, "sparseedge", "S", 0, ("steps", "trace"))
    cases["context390"] = trajectory(edge[0], totals)
    launches = edge[0]["trace"][0]["stress"]
    first, seen = [], []
    used = set()
    for n, w, pattern, _, measurements in launches:
        if pattern == "tied":
            key = (w, layout(n, w))
            (seen if key in used else first).append(measurements)
            used.add(key)
    init = dict(
        families=len(first),
        above_50_ms=sum(v[0] > 50000000 for v in first),
        slowest_first_ms=round(max(v[0] for v in first) / 1e6, 4),
        first_ms=round(median(v[0] for v in first) / 1e6, 4),
        repeat_ms=round(median(x for v in first for x in v[1:]) / 1e6, 4),
        same_family_ms=round(median(v[0] for v in seen) / 1e6, 4),
    )
    return dict(totals=dict(totals), cases=cases, mask_setup=init)


def request_stats(pairs, quality, complete, daily):
    expected = [
        (task[0], k, rep)
        for rep in range(2)
        for j, (task, _, _) in enumerate(sparse_jobs())
        for k in ("aV" if (j + rep) % 2 == 0 else "Va")
    ]
    require(
        [(r["name"], r["k"], r["rep"]) for r in pairs] == expected,
        "Wrong request order",
    )
    results = {}
    for label, group in zip(
        ("sparsepair", "quality", "complete", "daily"),
        (pairs, quality, complete, daily),
    ):
        require(group and all(r["suite"] == label for r in group), "Unexpected suite")
        for r in group:
            allowed = (
                META
                | ({"ok"} if r["suite"] != "complete" else set())
                | ({"grouped"} if r["k"] == "V" else set())
            )
            require(
                set(r) == allowed and r["k"] in ("a", "V"), "Unexpected timed fields"
            )
        if group is daily:
            continue
        c = compare(group, "a", "V")
        results[label] = dict(
            **split(group, "a", "V"),
            new_errors=c["new_errors"],
            mismatches=c["mismatches"],
        )
    results["sample"] = sample_summary(daily, "aV")
    for key in ("a", "V"):
        results["sample"][key]["ttft"] = median(
            r["ttft"] for r in daily if r["k"] == key
        )
    counts = {}
    for group in (pairs, quality, complete, daily):
        hits = Counter()
        for r in group:
            if r["k"] == "V":
                check_grouped(r)
                hits.update(r["grouped"])
        counts[group[0]["suite"]] = dict(hits)
    results["layers"] = counts
    results["by_case"] = {
        task[0]: split(pairs, "a", "V", lambda r: r["name"] == task[0])
        for task, _, _ in sparse_jobs()
    }
    subsets = {
        "active": lambda r: r["p"] >= 2052,
        "new_lists": lambda r: r["name"].startswith("pick"),
        "natural_active": lambda r: r["p"] >= 2052 and r["finish"] == "stop",
    }
    for name, fn in subsets.items():
        results[name] = [
            split(pairs, "a", "V", lambda r: fn(r) and (rep is None or r["rep"] == rep))
            for rep in (None, 0, 1)
        ]
    return results


def evaluate(folder):
    def load(name):
        return [
            json.loads(s)
            for s in (folder / (name + ".ndjson")).read_text().splitlines()
        ]

    return dict(
        trace=diagnostics(load("sparsebase"), load("sparse"), load("sparseedge")),
        requests=request_stats(
            *(
                load(n)
                for n in (
                    "sparsepair",
                    "sparse-quality",
                    "sparse-complete",
                    "sparse-daily",
                )
            )
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    print(json.dumps(evaluate(p.parse_args().folder), indent=2))
