"""Recompute launch sensitivity and prior-window proposal coverage."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import band_probe
from branch_replay import SITES
import branch_report
from branch_report import TRACE, ms, natural, vector
from dispatch_report import request_summary, timed
from joint_report import read
import launch_probe as lp
from rollback_report import BASE, require, validate

CHECKS = dict(down=480, up=323, entry=60, exit=60, draft=6)
BYTES = dict(
    down=(79 + 81) * 4 * 8192 * 2 + 81 * 4 * 4 * 260 * 4,
    up=81 * 4 * (2048 + 4) * 2,
    entry=30 * 4 * 12352 * 2,
    exit=30 * 4 * 2048 * 2,
    draft=3 * 248320 * 2,
)


def verify_request(row, a, t, suite, k, field):
    validate(row, a, suite, k, 0, ["branch"])
    b = row["branch"]
    require(
        set(b) == TRACE | {field}
        and all(
            type(b[key]) is type(t["branch"][key]) and b[key] == t["branch"][key]
            for key in TRACE
        ),
        "Changed request trajectory",
    )
    return b[field]


def counters(site):
    require(
        set(site) == {"bytes", "receipts", "site", "times", "proof"}
        and natural(site["site"]),
        "Unknown capture fields",
    )
    require(
        site["bytes"] == BYTES and all(natural(x) for x in site["bytes"].values()),
        "Unexpected transfer size",
    )
    proofs = [[208, 8, 30], [208, 8, 30]]
    for group in lp.GROUPS.values():
        proofs.extend([[208, 8, 30 + sum(CHECKS[x] for x in group)]] * len(lp.CONTROLS))
    require(
        site["proof"] == proofs and all(vector(row, 3) for row in site["proof"]),
        "Incomplete proof",
    )
    expected = []
    actual = 0
    for arm in (*lp.ARMS[1:], *lp.schedule(site["site"])):
        if arm == "native":
            continue
        label, _, mode = arm.partition("_")
        count = (
            sum(lp.COUNTS[x] for x in lp.GROUPS[label])
            if mode and mode != "ready"
            else 0
        )
        expected.append(count)
        if mode in ("stamp", "copy", "extra"):
            actual += count
    require(
        vector(site["receipts"], len(expected)) and site["receipts"] == expected,
        "Lost a dependency marker",
    )
    return dict(
        timed=len(site["times"]),
        states=len(proofs) * 216,
        local=sum(x[-1] for x in proofs),
        device_markers=actual,
        edge_markers=sum(expected) - actual,
    )


def site_summary(site):
    arms = timed(site, lp)
    order = list(lp.schedule(site["site"]))
    n = len(lp.ARMS)
    blocks = [
        dict(zip(order[j : j + n], site["times"][j : j + n], strict=True))
        for j in range(0, n * lp.REPS, n)
    ]

    def delta(a, b):
        return median(sum(g[a]) - sum(g[b]) for g in blocks)

    gaps = {}
    for name in lp.GROUPS:
        gaps[name] = [
            delta(name + "_" + a, name + "_" + b)
            for a, b in (("stamp", "edge"), ("copy", "stamp"))
        ] + [delta(name + "_extra", "mirror")]
    return arms, gaps


def launch(rows, base, trace):
    totals = Counter()
    samples = []
    for row, a, t in zip(rows, base, trace, strict=True):
        sites = verify_request(row, a, t, "launch", "N", "joint")
        require(
            [s["site"] for s in sites] == [x for x in SITES if x < a["cycles"]],
            "Changed replay sites",
        )
        totals.update(cycles=a["cycles"], sites=len(sites))
        for site in sites:
            totals.update(counters(site))
            samples.append(site_summary(site))
    result = {}
    for name in lp.ARMS:
        v = [s[name] for s, _ in samples]
        result[name] = dict(
            zip(
                ("host", "decision", "chain", "delta", "vs_hooks"),
                [ms(median(x[k] for x in v)) for k in (0, 2, 3, 4, 5)],
                strict=True,
            ),
            wins=sum(x[4] < 0 for x in v),
        )
    return dict(
        totals=dict(totals),
        instrumented=request_summary(rows),
        arms=result,
        gaps={
            group: [
                ms(median(values))
                for values in zip(*(g[group] for _, g in samples), strict=True)
            ]
            for group in lp.GROUPS
        },
    )


def coverage(rows, base, trace):
    skips = Counter()
    counts = {name: Counter() for name in band_probe.LABELS}
    for row, a, t in zip(rows, base, trace, strict=True):
        data = verify_request(row, a, t, "bands", "Q", "bands")
        require(set(data) == {"skips", "hist"}, "Extra proposal field")
        missing = data["skips"]
        require(
            type(missing) is dict
            and set(missing) <= {"copy", "prior", "boundary"}
            and all(natural(v) and v > 0 for v in missing.values())
            and missing.get("copy", 0) == t["branch"]["copies"]
            and 1 <= missing.get("prior", 0) <= t["branch"]["copies"] + 1,
            "Invalid proposal exclusions",
        )
        skips.update(missing)
        eligible = a["cycles"] - sum(missing.values())
        prior = None
        for name, hist in zip(band_probe.LABELS, data["hist"], strict=True):
            require(
                type(hist) is list
                and len(hist) == 4
                and all(vector(r, 4) for r in hist),
                "Invalid coverage matrix",
            )
            accepts = list(map(sum, hist))
            require(
                sum(accepts) == eligible and (prior is None or accepts == prior),
                "Changed acceptance counts",
            )
            prior = accepts
            counts[name].update(
                starts=eligible,
                complete=sum(r[3] for r in hist),
                accepted=sum(i * c for i, c in enumerate(accepts)),
                lost=sum(
                    c * max(i - j, 0)
                    for i, r in enumerate(hist)
                    for j, c in enumerate(r)
                ),
            )
        for w in band_probe.WIDTHS:
            options = [
                data["hist"][band_probe.LABELS.index(f"{w}x{k}")]
                for k in band_probe.KEEP
                if k < w
            ]
            for left, right in zip(options, options[1:]):
                require(
                    all(
                        sum(x[:m]) >= sum(y[:m])
                        for x, y in zip(left, right, strict=True)
                        for m in (1, 2, 3)
                    ),
                    "Nested buckets lost candidates",
                )
    return dict(instrumented=request_summary(rows), skips=dict(skips), policies=counts)


def bucket(d, cycles, proof, greedy):
    fields = {"active", "skips", "calls"}
    if proof:
        fields.add("matches")
    require(
        set(d) == fields
        and all(natural(n) for n in d.values())
        and d["active"] + d["skips"] == cycles
        and d["calls"] == 3 * d["active"]
        and (not proof or d["matches"] <= d["calls"])
        and (greedy or d["active"] == 0),
        "Unexpected draft coverage",
    )


def shadow(rows, base, trace):
    summary = Counter()
    for row, a, t in zip(rows, base, trace, strict=True):
        result = verify_request(row, a, t, "bucketproof", "G", "bucket")
        bucket(result, row["cycles"], True, True)
        require(
            result["active"] > 0 and result["skips"] >= t["branch"]["copies"],
            "Inactive proof",
        )
        summary.update(result)
    return dict(totals=dict(summary), instrumented=request_summary(rows))


def check_live(row, task, n, rep, greedy, key, suite="bucketlive"):
    from benchmark import INDEX
    from compare import digest
    import re
    import bucket_cases as cases

    extra = cases.EXTRA[key]
    validate(row, row, suite, key, rep, list(extra))
    scored = suite == "bucketlive" or n != 2048
    finish = "tool_calls" if task[0].startswith("工具") else "stop"
    require(
        row["name"] == task[0]
        and row["n"] == n
        and row["case_sha256"] == digest(task)
        and row["checkpoint_index"] == INDEX
        and re.fullmatch("[a-f0-9]{64}", row["comparable_sha256"])
        and row["think"] is task[2]
        and row["greedy"] is greedy
        and (type(row.get("ok")) is bool if scored else "ok" not in row)
        and row["policy"] is None
        and row["finish"] == finish
        and all(natural(row[k]) for k in ("p", "g", "rea", "cycles", "n", "cached"))
        and 0 < row["cycles"] < row["g"] < n
        and row["p"] > 0
        and row["cached"] == 0
        and row["rea"] < row["g"]
        and (row["rea"] > 0) == task[2],
        "Invalid live task",
    )
    if "bucket" in extra:
        bucket(row["bucket"], row["cycles"], False, greedy)
    if "hc" in extra:
        d = row["hc"]
        require(
            set(d)
            == (
                {"active", "excluded", "calls", "down"}
                if greedy
                else {"active", "excluded", "calls"}
            )
            and all(natural(n) for n in d.values())
            and d["active"] + d["excluded"] == row["cycles"]
            and d["calls"] == d.get("down", 0) == 81 * d["active"]
            and bool(d["active"]) == greedy,
            "Invalid mixer coverage",
        )


def remaining(groups):
    """Planning estimates at fixed token counts and active-window counts."""
    costs = []
    for pair in groups:
        a, o = pair["a"], pair["O"]
        n = o["bucket"]["active"]
        require(n > 0, "Inactive budget trial")
        costs.append((o["g"] / o["t"] - a["g"] / (1.25 * a["t"])) / n)
    wall = sum(pair["O"]["wall"] - 0.85 * pair["a"]["wall"] for pair in groups)
    active = sum(pair["O"]["bucket"]["active"] for pair in groups)
    return dict(
        median_pair_gap_ms=round(median(costs) * 1000, 4),
        total_gap_s=round(wall, 4),
        total_gap_ms_per_window=round(wall * 1000 / active, 4),
    )


def group_stats(groups, keys=None):
    from branch_report import percent
    import bucket_cases as cases

    output = {}
    for key in keys or cases.ARMS:
        entries = [g[key] for g in groups]
        scored = "ok" in entries[0]
        require(all(("ok" in r) == scored for r in entries), "Mixed scoring")
        info = request_summary(
            entries if scored else [dict(r, ok=False) for r in entries]
        )
        if not scored:
            del info["ok"]
        output[key] = dict(
            **info,
            cycles=sum(x["cycles"] for x in entries),
            active_draft=sum(x.get("bucket", {}).get("active", 0) for x in entries),
            active_mixer=sum(x.get("hc", {}).get("active", 0) for x in entries),
            rate_pct=percent(median(g[key]["t"] / g["a"]["t"] - 1 for g in groups)),
            saved_pct=percent(
                1
                - sum(x["wall"] for x in entries) / sum(g["a"]["wall"] for g in groups)
            ),
            wins=sum(g[key]["t"] > g["a"]["t"] for g in groups),
            equal=sum(
                g[key]["comparable_sha256"] == g["a"]["comparable_sha256"]
                for g in groups
            ),
        )
    return {"pairs": len(groups), **output}


def live(rows):
    import bucket_cases as cases
    from collections import defaultdict

    groups = defaultdict(dict)
    for r, (task, n, _, rep, greedy, key) in zip(rows, cases.plan(), strict=True):
        check_live(r, task, n, rep, greedy, key)
        groups[greedy, rep, task[0]][key] = r
    subsets = defaultdict(list)
    for (greedy, rep, name), g in groups.items():
        require(set(g) == set(cases.ARMS), "Missing arm")
        for key in cases.ARMS[1:]:
            ref = g["a"]
            if key in "XO" and greedy:
                ref = dict(ref, cycles=g[key]["cycles"])
            validate(g[key], ref, "bucketlive", key, rep, list(cases.EXTRA[key]))
        require(
            g["X"]["cycles"] == g["O"]["cycles"]
            and g["X"]["bucket"] == g["O"]["bucket"],
            "Changed proposal path with mixer",
        )
        if greedy:
            for label in ("greedy", name, "pass" + str(rep)):
                subsets[label].append(g)
            if name in cases.EXTENDED:
                subsets["extended"].append(g)
            if name in cases.SHORT:
                subsets["short"].append(g)
        else:
            subsets["sample"].append(g)
    require(
        all(g["X"]["bucket"]["active"] > 0 for g in subsets["extended"]),
        "Draft path never exercised",
    )
    result = {k: group_stats(v) for k, v in subsets.items()}
    result["extended"]["remaining"] = remaining(subsets["extended"])
    return result


def controls(rows):
    import bucket_cases as cases

    grouped = {128: [], 2048: [], 256: []}
    pair = {}
    for r, (task, n, _, rep, greedy, key) in zip(
        rows, cases.control_plan(), strict=True
    ):
        check_live(r, task, n, rep, greedy, key, "bucketcheck")
        pair[key] = r
        if len(pair) == 2:
            candidate = pair["O"]
            ref = dict(pair["a"], cycles=candidate["cycles"])
            validate(candidate, ref, "bucketcheck", "O", 0, list(cases.EXTRA["O"]))
            grouped[n].append(pair)
            pair = {}
    require(not pair, "Incomplete control pair")
    result = {
        label: group_stats(grouped[n], "aO")
        for label, n in (("quality", 128), ("complete", 2048), ("cold", 256))
    }
    result["complete"]["remaining"] = remaining(grouped[2048])
    return result


def analyze(directory):
    ref = tuple(branch_report.read(BASE))
    required = branch_report.analyze(*ref)["required_ms"]
    base, trace = ref[:2]
    return dict(
        required_ms=required,
        reference=request_summary(base),
        launch=launch(read(directory, "launch"), base, trace),
        bands=coverage(read(directory, "bands"), base, trace),
        bucketproof=shadow(read(directory, "bucketproof"), base, trace),
        bucketlive=live(read(directory, "bucketlive")),
        bucketcheck=controls(read(directory, "bucketcheck")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BASE)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
