"""Validate expert read accounting and combined-worker live trials."""

import argparse
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path
import re
from statistics import median

import branch_report
from branch_report import TRACE, ms, natural, percent, vector
from branch_replay import SITES
from benchmark import INDEX
from compare import digest
from dispatch_report import request_summary
from joint_report import read, timing, summarize
from launch_report import bucket, group_stats
import overlap_cases as cases
import overlap_probe as op
import read_probe as rp
from rollback_report import BASE, require, validate


def coverage(r, extra):
    greedy, cycles = r["greedy"], r["cycles"]
    require(natural(cycles) and 0 < cycles < r["g"], "Invalid cycle count")
    if "bucket" in extra:
        bucket(r["bucket"], cycles, False, greedy)
        require(bool(r["bucket"]["active"]) == greedy, "Unexpected draft activation")
    if "hc" in extra:
        d = r["hc"]
        require(
            set(d)
            == (
                {"active", "calls", "excluded", "down"}
                if greedy
                else {"active", "calls", "excluded"}
            )
            and all(natural(v) for v in d.values())
            and d["active"] + d["excluded"] == cycles
            and d["calls"] == d.get("down", 0) == 81 * d["active"]
            and bool(d["active"]) == greedy,
            "Wrong mixer coverage",
        )
    if "shared" in extra:
        d = r["shared"]
        require(
            set(d) == {"active", "calls", "skips"}
            and all(natural(v) for v in d.values())
            and d["active"] + d["skips"] == cycles
            and d["calls"] == 40 * d["active"]
            and bool(d["active"]) == greedy,
            "Wrong shared coverage",
        )
        if "hc" in extra:
            require(d["active"] == r["hc"]["active"], "Disjoint target paths")


def reference(rows, base):
    counts = Counter()
    for r, a in zip(rows, base, strict=True):
        validate(
            r,
            dict(a, cycles=r["cycles"]),
            "combinedtrace",
            "M",
            0,
            ["bucket", "hc", "branch"],
        )
        coverage(r, ("bucket", "hc"))
        b = r["branch"]
        require(
            set(b) == TRACE
            and re.fullmatch("[0-9a-f]{64}", b["trajectory_sha256"])
            and all(natural(b[k]) for k in TRACE - {"trajectory_sha256"})
            and b["queued"] == a["g"] - 1
            and b["copies"] <= min(r["bucket"]["skips"], r["hc"]["excluded"])
            and b["rejections"] <= r["cycles"],
            "Invalid trajectory",
        )
        counts.update(
            cycles=r["cycles"],
            copies=b["copies"],
            rejections=b["rejections"],
            mixer=r["hc"]["active"],
            draft=r["bucket"]["active"],
        )
    return dict(totals=dict(counts), requests=request_summary(rows))


def proof(data, module):
    reads = module is rp
    require(
        set(data)
        == {"site", "proof", "times", "prefixes"} | ({"receipts"} if reads else set())
        and natural(data["site"]),
        "Unexpected replay",
    )
    local = 200 if reads else 280
    expected = [[208, 8, 0]] + [[208, 8, local]] * (len(module.ARMS) - 1)
    extra = [[n, 208, 8, local] for n in (0, 2, 3) for _ in module.PREFIXES]
    require(
        data["proof"] == expected
        and all(vector(v, 3) for v in data["proof"])
        and data["prefixes"] == extra
        and all(vector(v, 4) for v in data["prefixes"]),
        "Incomplete state comparisons",
    )
    marks = []
    if reads:
        for arm in chain(rp.ARMS[1:], rp.schedule(data["site"]), rp.PREFIXES * 3):
            group, _, mode = arm.partition("_")
            if mode:
                marks.append(sum(40 * 32 * rp.TILES[x] for x in rp.GROUPS[group]))
        require(
            vector(data["receipts"], len(marks)) and marks == data["receipts"],
            "Unverified expert work",
        )
    n = len(expected) + len(extra)
    return dict(
        sites=1,
        states=216 * n,
        local=local * (n - 1),
        timed=module.REPS * len(module.ARMS),
        receipts=sum(marks),
    )


def contrasts(s, module):
    arms = module.ARMS
    n = len(arms)
    items = list(zip(module.schedule(s["site"]), s["times"], strict=True))
    blocks = [dict(items[i : i + n]) for i in range(0, len(items), n)]

    def diff(a, b):
        return median(sum(g[a]) - sum(g[b]) for g in blocks)

    if module is op:
        return {
            name + "_vs_ordered": diff(name, "ordered")
            for name in ("early", "logits", "topk")
        }
    return {
        k + "_" + a + "_vs_" + b: diff(k + "_" + a, k + "_" + b)
        for k in rp.GROUPS
        for a, b in (
            ("read", "tag"),
            ("meta", "tag"),
            ("words", "tag"),
            ("read", "words"),
            ("stride", "read"),
            ("full", "read"),
            ("full", "stride"),
        )
    }


def replay(rows, refs, module):
    suite, key = ("readcost", "0") if module is rp else ("overlap", "1")
    summary = Counter()
    points = []
    gaps = defaultdict(list)
    for r, ref in zip(rows, refs, strict=True):
        validate(r, ref, suite, key, 0, ["bucket", "hc", "branch"])
        coverage(r, ("bucket", "hc"))
        b = r["branch"]
        require(
            set(b) == TRACE | {"joint"}
            and all(
                b[k] == ref["branch"][k] and type(b[k]) is type(ref["branch"][k])
                for k in TRACE
            )
            and r["bucket"] == ref["bucket"]
            and r["hc"] == ref["hc"],
            "Changed combined path",
        )
        require(
            [s["site"] for s in b["joint"]] == [i for i in SITES if i < r["cycles"]],
            "Different sites",
        )
        for s in b["joint"]:
            summary.update(proof(s, module))
            points.append(timing(s, module))
            for k, d in contrasts(s, module).items():
                gaps[k].append(d)
    return dict(
        totals=dict(summary),
        instrumented=request_summary(rows),
        arms=summarize(points),
        paired_deltas_ms={k: ms(median(v)) for k, v in gaps.items()},
    )


def check_task(row, task, n, rep, greedy, key, suite="routepair"):
    fields = cases.EXTRA[key]
    validate(row, row, suite, key, rep, list(fields))
    finish = "tool_calls" if task[0].startswith("工具") else "stop"
    unscored = suite == "routecheck" and n == 2048
    warm = task == cases.WARM
    require(
        row["name"] == task[0]
        and row["n"] == n
        and row["case_sha256"] == digest(task)
        and row["checkpoint_index"] == INDEX
        and re.fullmatch("[0-9a-f]{64}", row["comparable_sha256"])
        and row["think"] is task[2]
        and row["greedy"] is greedy
        and row["policy"] is None
        and all(natural(row[k]) for k in ("p", "g", "rea", "cached", "n"))
        and row["p"] > 0
        and row["cached"] == 0
        and row["rea"] <= row["g"]
        and (row["rea"] > 0) == task[2]
        and (
            row["finish"] == "length" and row["g"] == 90 and "ok" not in row
            if warm
            else row["finish"] == finish
            and 0 < row["g"] < n
            and ("ok" not in row if unscored else type(row.get("ok")) is bool)
        ),
        "Wrong route task",
    )
    coverage(row, fields)


def live(rows, control=False, *, cold=False):
    if cold:
        control = True
    keys = cases.CONTROL if control else cases.ARMS
    suite = "routecheck" if control else "routepair"
    plan = cases.control_plan if control else cases.plan
    warm = ((cases.WARM, 90, None, 0, True, k) for k in keys)
    if cold:
        suite = "routecold"
        plan = cases.cold_plan
    groups = defaultdict(dict)
    for r, (task, n, _, rep, greedy, k) in zip(rows, chain(warm, plan()), strict=True):
        check_task(r, task, n, rep, greedy, k, suite)
        groups[task[0], rep, greedy][k] = r
    segments = defaultdict(list)
    for (name, rep, greedy), g in groups.items():
        require(set(g) == set(keys), "Incomplete group")
        if not greedy and rep >= 4:
            require(len({r["p"] for r in g.values()}) == 1, "Different input sizes")
            segments["independent"].append(g)
            continue
        for k in keys[1:]:
            a = g["a"]
            if greedy and k in "24":
                a = dict(a, cycles=g[k]["cycles"])
            validate(g[k], a, suite, k, rep, list(cases.EXTRA[k]))
        require(
            g["4"]["cycles"] == g["2"]["cycles"]
            and g["4"]["bucket"] == g["2"]["bucket"]
            and g["4"]["hc"] == g["2"]["hc"],
            "Different dynamic trajectory counts",
        )
        if not greedy:
            segments["seeded"].append(g)
        elif name == cases.WARM[0]:
            segments["setup"].append(g)
        elif control:
            segments[
                {128: "quality", 2048: "complete", 256: "cold"}[g["a"]["n"]]
            ].append(g)
        else:
            for label in (name, "greedy", "pass" + str(rep)):
                segments[label].append(g)
            if name in cases.EXTENDED:
                segments["extended"].append(g)
            if name in cases.SHORT:
                segments["short"].append(g)
    results = {}
    for label, batch in segments.items():
        info = group_stats(batch, keys)
        for k in keys:
            info[k]["active_shared"] = sum(
                g[k].get("shared", {}).get("active", 0) for g in batch
            )
        if label == "independent":
            for k in keys:
                for field in ("rate_pct", "saved_pct", "wins"):
                    info[k].pop(field)
        else:
            info["joint_vs_dynamic"] = dict(
                rate_pct=percent(median(g["4"]["t"] / g["2"]["t"] - 1 for g in batch)),
                saved_pct=percent(
                    1
                    - sum(g["4"]["wall"] for g in batch)
                    / sum(g["2"]["wall"] for g in batch)
                ),
                wins=sum(g["4"]["t"] > g["2"]["t"] for g in batch),
            )
        results[label] = info
    # The first use is an ordinary warmup with a capped generation budget.
    # Keep it distinct but account for its time alongside all greedy responses.
    for k in keys:
        times = [r["wall"] for r in rows if r["greedy"] and r["k"] == k]
        results["setup"][k]["inclusive_s"] = round(sum(times), 4)
    return results


def cold_repeat(rows, checks):
    result = live(rows, cold=True)
    previous = {r["k"]: r for r in checks if r["name"] == "cold1316"}
    for r in rows:
        if r["name"] == "cold1316":
            k = r["k"]
            validate(r, previous[k], "routecold", k, r["rep"], list(cases.EXTRA[k]))
            require(
                all(r[t] == previous[k][t] for t in cases.EXTRA[k]),
                "Changed long-input activity",
            )
    return result


def analyze(directory):
    original = tuple(branch_report.read(BASE))
    branch_report.analyze(*original)
    ref = read(directory, "combinedtrace")
    checks = read(directory, "routecheck")
    return dict(
        stock=request_summary(original[0]),
        combined=reference(ref, original[0]),
        readcost=replay(read(directory, "readcost"), ref, rp),
        overlap=replay(read(directory, "overlap"), ref, op),
        routepair=live(read(directory, "routepair")),
        routecheck=live(checks, True),
        routecold=cold_repeat(read(directory, "routecold"), checks),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=BASE)
    print(json.dumps(analyze(p.parse_args().directory), indent=2))
