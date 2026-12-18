"""Audit dependent replays and paired HC trials using only public counters."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median

from benchmark import INDEX
import branch_report
from branch_report import TRACE, natural, vector, ms, percent
from branch_replay import SITES
from compare import digest
import hc_cases
import hc_rows
import joint_probe
from rollback_report import BASE, require, validate


def read(root, name):
    return [json.loads(s) for s in (root / (name + ".ndjson")).read_text().splitlines()]


def proof(c, hc):
    require(
        set(c)
        == (
            {"site", "proof", "times", "prefixes"} if hc else {"site", "proof", "times"}
        ),
        "Unexpected replay fields",
    )
    # Capture, mirror, then one proof per substitution. 104 arrays after each
    # commit plus the three proposals, three distributions and four cache arrays.
    if hc:
        expected = [0] + [803] * 14
        extra = [[m, 208, 8, 803] for m in (0, 2, 3) for _ in range(2)]
        require(
            c["prefixes"] == extra and all(vector(row, 4) for row in c["prefixes"]),
            "Missing partial or full commit",
        )
    else:
        expected = [0, 0, 30, 30, 90, 30, 239, 1, 1, 1, 1, 3, 4, 90, 329, 333, 40, 44]
        extra = []
    require(
        c["proof"] == [[208, 8, x] for x in expected]
        and all(vector(row, 3) for row in c["proof"]),
        "Missing state, draft or predecessor checks",
    )
    return 216 * (len(extra) + len(expected)), sum(expected) + sum(x[3] for x in extra)


def timing(c, module):
    arms = module.ARMS
    width = len(arms)
    require(
        len(c["times"]) == module.REPS * width
        and all(vector(z, 4) and min(z) > 0 for z in c["times"]),
        "Missing or invalid timing",
    )
    rows = list(zip(module.schedule(c["site"]), c["times"], strict=True))
    groups = [dict(rows[i : i + width]) for i in range(0, len(rows), width)]
    require(all(set(g) == set(arms) for g in groups), "Incomplete group")
    return {
        arm: [
            median(g[arm][0] for g in groups),
            median(sum(g[arm][:2]) for g in groups),
            median(sum(g[arm]) for g in groups),
            median(sum(g["native"]) - sum(g[arm]) for g in groups),
            median(sum(g["mirror"]) - sum(g[arm]) for g in groups),
            median(sum(g["native"][:2]) - sum(g[arm][:2]) for g in groups),
        ]
        for arm in arms
    }


def summarize(sites):
    return {
        name: dict(
            host_ms=ms(median(s[name][0] for s in sites)),
            target_ms=ms(median(s[name][1] for s in sites)),
            pair_ms=ms(median(s[name][2] for s in sites)),
            saved_ms=ms(median(s[name][3] for s in sites)),
            saved_vs_wrapper_ms=ms(median(s[name][4] for s in sites)),
            target_saved_ms=ms(median(s[name][5] for s in sites)),
            faster=sum(s[name][3] > 0 for s in sites),
        )
        for name in sites[0]
    }


def replay(rows, refs, trace, hc):
    module = hc_rows if hc else joint_probe
    suite, k = ("hcrows", "H") if hc else ("joint", "J")
    totals = Counter()
    sites = []
    for row, a, t in zip(rows, refs, trace, strict=True):
        validate(row, a, suite, k, 0, ["branch"])
        b = row["branch"]
        require(
            set(b) == TRACE | {"joint"}
            and all(
                type(b[x]) is type(t["branch"][x]) and b[x] == t["branch"][x]
                for x in TRACE
            ),
            "Changed trajectory",
        )
        captures = b["joint"]
        require(
            [c["site"] for c in captures] == [i for i in SITES if i < a["cycles"]],
            "Changed replay sites",
        )
        totals["cycles"] += a["cycles"]
        for c in captures:
            require(natural(c["site"]), "Invalid site")
            states, local = proof(c, hc)
            sites.append(timing(c, module))
            totals.update(
                dict(sites=1, states=states, local=local, timed=len(c["times"]))
            )
    return dict(totals=dict(totals), arms=summarize(sites))


def metrics(pairs):
    def stats(items):
        return dict(
            ttft=round(median(x["ttft"] for x in items), 4),
            t=round(median(x["t"] for x in items), 4),
            wall=round(sum(x["wall"] for x in items), 4),
            ok=sum(x["ok"] for x in items),
            tokens=sum(x["g"] for x in items),
            reasoning=sum(x["rea"] for x in items),
        )

    a, w = zip(*pairs, strict=True)
    return dict(
        pairs=len(pairs),
        a=stats(a),
        w=stats(w),
        equal=sum(x["comparable_sha256"] == y["comparable_sha256"] for x, y in pairs),
        rate_pct=percent(median(y["t"] / x["t"] - 1 for x, y in pairs)),
        wall_saved_pct=percent(
            1 - sum(y["wall"] for y in w) / sum(x["wall"] for x in a)
        ),
        wins=sum(y["t"] > x["t"] for x, y in pairs),
        active=sum(x["hc"]["active"] for x in w),
        bypass=sum(x["hc"]["excluded"] for x in w),
    )


def online(rows, *, mixer=False, seeded=False):
    if mixer:
        import mixer_cases as cases

        suite, candidate = "mixpair", "Z"
    else:
        cases, suite, candidate = hc_cases, "hcpair", "W"
    plan = cases.plan
    if seeded:
        require(mixer, "Missing seeded suite")
        plan, suite = cases.seeded_plan, "mixseeds"
    groups = defaultdict(dict)
    for row, (task, n, _, rep, greedy, k) in zip(rows, plan(), strict=True):
        validate(row, row, suite, k, rep, ["hc"] if k == candidate else [])
        require(
            row["name"] == task[0]
            and row["n"] == n
            and row["case_sha256"] == digest(task)
            and row["checkpoint_index"] == INDEX
            and re.fullmatch("[0-9a-f]{64}", row["comparable_sha256"])
            and row["think"] is task[2]
            and row["greedy"] is greedy
            and type(row["ok"]) is bool
            and row["policy"] is None
            and all(natural(row[x]) for x in ("p", "g", "n", "cycles", "rea", "cached"))
            and 0 < row["cycles"] < row["g"] < n
            and row["p"] > 0
            and row["cached"] == 0
            and (row["rea"] > 0) == task[2]
            and row["rea"] < row["g"]
            and row["finish"] == "stop",
            "Invalid paired workload",
        )
        if k == candidate:
            counts = row["hc"]
            fields = {"active", "excluded", "calls"}
            if mixer and greedy:
                fields.add("down")
            require(
                set(counts) == fields
                and ("down" not in fields or counts["down"] == counts["calls"])
                and all(natural(x) for x in counts.values())
                and counts["active"] + counts["excluded"] == row["cycles"]
                and counts["calls"] == 81 * counts["active"]
                and (counts["active"] > 0) == greedy,
                "Invalid HC coverage or sampled path",
            )
        groups[greedy, task[0], rep][k] = row

    subsets = defaultdict(list)
    for (greedy, name, rep), group in groups.items():
        x, y = group["a"], group[candidate]
        require(x["p"] == y["p"], "Prompt length changed")
        if greedy or seeded:
            validate(y, x, suite, candidate, rep, ["hc"])
        if greedy:
            if mixer and not seeded:
                if name in ("rolling", "shadow", "archive"):
                    subsets["extended"].append((x, y))
                if name in ("steps", "shelves"):
                    subsets["short"].append((x, y))
            for key in ("greedy", name, "pass" + str(rep)):
                subsets[key].append((x, y))
        else:
            subsets["sample"].append((x, y))
    result = {k: metrics(v) for k, v in subsets.items()}
    if mixer:
        for data in result.values():
            data["z"] = data.pop("w")
    return result


def cold(rows, paired):
    import cold_map
    from prefill_report import steps

    refs = {}
    report = defaultdict(dict)
    for row, (task, expected, rep, mode) in zip(rows, cold_map.plan(), strict=True):
        name = task[0]
        ref = refs.setdefault(name, row)
        validate(row, ref, "coldmap", "Y", rep, ["chunks"])
        require(
            row["case_sha256"] == digest(task)
            and name == row["name"]
            and row["checkpoint_index"] == INDEX
            and row["greedy"] is True
            and row["think"] is False
            and row["policy"] is None
            and row["ok"] is True
            and row["p"] == {"buoys": 11487, "cold1316": 35598}[name]
            and all(natural(row[k]) for k in ("p", "g", "rea", "cycles", "n", "cached"))
            and row["rea"] == row["cached"] == 0
            and row["finish"] == "stop"
            and 0 < row["cycles"] < row["g"] < row["n"] == 256
            and re.fullmatch("[a-f0-9]{64}", row["comparable_sha256"]),
            "Cold retrieval changed",
        )
        if name == "buoys":
            prior = next(x for x in paired if x["name"] == "buoys" and x["k"] == "a")
            validate(row, prior, "coldmap", "Y", rep, ["chunks"])
        result = dict(ttft=row["ttft"], rate=row["t"], wall=round(row["wall"], 4))
        report[name][mode] = result
        if mode == "plain":
            require(row["chunks"] == [], "Unexpected instrumentation")
            continue
        sizes = steps("a", row["p"])
        require(len(row["chunks"]) == 2 * len(sizes), "Missing block")
        cost = Counter()
        offset = 0
        for i, n in enumerate(sizes):
            draft, target = row["chunks"][2 * i : 2 * i + 2]
            for item, kind in ((target, "target"), (draft, "draft")):
                main = kind == "target"
                require(
                    set(item) == {"kind", "rows", "ops", "host", "elapsed"}
                    and item["kind"] == kind
                    and natural(item["rows"])
                    and item["rows"] == n - int(not main and i == 0)
                    and natural(item["host"])
                    and natural(item["elapsed"])
                    and 0 < item["host"] <= item["elapsed"],
                    "Invalid block",
                )
                cost[kind] += item["elapsed"]
                ops = item["ops"]
                if mode == "chunk":
                    require(ops == {}, "Phase overhead in block control")
                    continue
                expected_counts = (
                    dict(gdn=30, experts=40, hc=81, qsa=10, ple=1)
                    if main
                    else dict(hc=3, experts=1, qsa=1)
                )
                windows = (
                    2
                    if offset + n - int(not main) > 32768 and item["rows"] > 2048
                    else 1
                )
                expected_counts.update(
                    dict.fromkeys(cold_map.INNER, windows * expected_counts["qsa"])
                )
                require(
                    set(ops) == set(expected_counts)
                    and all(
                        vector(x, 2) and x[0] == expected_counts[k] and x[1] > 0
                        for k, x in ops.items()
                    )
                    and sum(ops[k][1] for k in cold_map.INNER) <= ops["qsa"][1],
                    "Incomplete stage capture",
                )
                if main:
                    cost.update({key: v[1] for key, v in ops.items()})
                local = sum(v[1] for k, v in ops.items() if k in cold_map.PHASES)
                require(
                    local + (0 if not main else draft["elapsed"]) <= item["elapsed"],
                    "Overlapping phase totals",
                )
            require(target["host"] >= draft["elapsed"], "Draft outside target interval")
            offset += n
        result.update(
            chunks=len(sizes),
            ms={k: ms(v) for k, v in cost.items()},
            fraction_pct={k: percent(v / cost["target"]) for k, v in cost.items()},
        )
    return dict(report)


def analyze(directory):
    reference = tuple(branch_report.read(BASE))
    required = branch_report.analyze(*reference)["required_ms"]
    return dict(
        required_ms=required,
        joint=replay(read(directory, "joint"), *reference[:2], False),
        hcrows=replay(read(directory, "hcrows"), *reference[:2], True),
        hcpair=online(read(directory, "hcpair")),
        coldmap=cold(read(directory, "coldmap"), read(directory, "hcpair")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BASE)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2, allow_nan=False))
