"""Audit fixed-start depth pricing and large-layer replay on synthetic prompts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import branch_report
import bulk_probe
from branch_report import TRACE, ms, natural, percent, vector
from joint_report import cold, read
from prefill_report import steps
from rollback_report import BASE, require, validate


def evidence_row(row):
    return dict(ttft=row["ttft"], rate=row["t"], wall=round(row["wall"], 4))


def layers(rows, prior):
    grouped = defaultdict(list)
    totals = Counter()
    online = {}
    status = defaultdict(Counter)
    layouts = []
    for row, ref in zip(rows, prior, strict=True):
        validate(row, ref, "bulk", "K", 0, ["layers"])
        online[row["name"]] = evidence_row(row)
        widths = steps("a", row["p"])
        last = len(widths) - 1
        wanted = [
            (pos, j, stage)
            for pos in (0, last // 2, last)
            for j in bulk_probe.LAYERS
            for stage in ("gdn", "experts")
        ]
        for site, (chunk, layer, stage) in zip(row["layers"], wanted, strict=True):
            expert = stage == "experts"
            fields = {"stage", "layer", "chunk", "rows", "proof", "test", "times"}
            require(
                set(site) == fields | ({"layout"} if expert else set())
                and site["stage"] == stage
                and all(natural(site[k]) for k in ("chunk", "rows", "layer"))
                and (site["chunk"], site["rows"], site["layer"])
                == (chunk, widths[chunk], layer),
                "Unexpected capture",
            )
            if expert:
                z = site["layout"]
                require(
                    vector(z, 7)
                    and z[:5] == [6, 6, 64, 64, 1024]
                    and 1 <= z[5] <= 256
                    and 0 < z[6] <= widths[chunk]
                    and z[5] * z[6] >= 8 * widths[chunk],
                    "Different expert layout",
                )
                layouts.append(z[5:])
            proof = site["proof"]
            trial = site["test"]
            require(
                len(proof) == (6 if expert else 12)
                and all(v is True for v in proof)
                and len(trial) == (1 if expert else 13)
                and all(type(v) is bool for v in trial),
                "Missing or failed reconstruction",
            )
            groups = (
                {"indirect": trial}
                if expert
                else dict(direct=trial[:5], merged=trial[5:9], dense=trial[9:])
            )
            for mode, flags in groups.items():
                status[mode]["".join("1" if v else "0" for v in flags)] += 1
            order = bulk_probe.schedule(last * 1000 + chunk * 100 + layer, stage)
            parts = bulk_probe.PARTS[stage]
            times = site["times"]
            require(
                vector(times, len(parts) * bulk_probe.REPS) and min(times) > 0,
                "Incomplete timings",
            )
            records = list(zip(order, times, strict=True))
            table = [
                dict(records[i : i + len(parts)])
                for i in range(0, len(times), len(parts))
            ]
            stats = {k: median(r[k] for r in table) for k in parts}
            contrasts = (
                [("packed", "indirect"), ("native", "mirror")]
                if expert
                else [
                    ("recur", "direct"),
                    ("native", "modified"),
                    ("input", "merged"),
                    ("input", "dense"),
                ]
            )
            stats.update(
                {
                    k + "_cost": median(r[k] - r[base] for r in table)
                    for base, k in contrasts
                }
            )
            grouped[stage, widths[chunk]].append(stats)
            totals.update(
                sites=1, control=len(proof), tests=len(trial), timed=len(times)
            )
    return dict(
        totals=totals,
        parity=status,
        expert_activity=[(min(col), max(col)) for col in zip(*layouts, strict=True)],
        workloads=online,
        stage={
            f"{stage}_{size}": dict(
                sites=len(values),
                ms={k: ms(median(s[k] for s in values)) for k in values[0]},
                wins={
                    k: sum(s[k] < 0 for s in values)
                    for k in values[0]
                    if k.endswith("_cost")
                },
            )
            for (stage, size), values in grouped.items()
        },
    )


def budget(q, rate, choices):
    """Compare local progress at the exact same observed starting positions.

    For a proposed factor f, choosing an individual trial improves the
    feasibility margin iff extra - f * rate * delta_seconds is positive.
    The sum of the positive terms maximizes that margin over all subsets.
    """
    extra = sum(gain for gain, _ in choices)
    expense = sum(delta for _, delta in choices) * 1e-9 * rate
    require(
        q + sum(min(0, delta) for _, delta in choices) * 1e-9 * rate > 0,
        "Negative estimated duration",
    )
    margin = (
        sum(max(0, gain - 1.25 * rate * delta * 1e-9) for gain, delta in choices)
        - 0.25 * q
    )
    lo, hi = (
        1.0,
        (q + extra) / (q + sum(min(0, delta) for _, delta in choices) * 1e-9 * rate),
    )
    for _ in range(48):
        f = (lo + hi) / 2
        if sum(max(0, g - f * rate * c * 1e-9) for g, c in choices) >= (f - 1) * q:
            lo = f
        else:
            hi = f
    return dict(
        n=len(choices),
        extra=extra,
        free_pct=percent(extra / q),
        priced_pct=percent((q + extra) / (q + expense) - 1),
        oracle_pct=percent(lo - 1),
        margin_at_25=round(margin, 3),
    )


def windows(branch, n, *, reverse=False):
    data = branch["depth"]
    require(
        set(data) == {"lengths", "skipped", "trials"} and len(data["lengths"]) == n,
        "Missing windows",
    )
    lengths = data["lengths"]
    expected = {}
    streak = 0
    for i, line in enumerate(lengths):
        require(vector(line, 4), "Invalid cycle")
        copy, width, m, size = line
        require(
            copy in (0, 1)
            and (copy or width == 3)
            and 0 < width
            and m <= width
            and size in (m + 1, m + 2),
            "Invalid prefix",
        )
        if streak:
            expected[i] = streak
        streak = streak + 1 if line == [0, 3, 3, 4] else 0
    require(
        sum(x[0] for x in lengths) == branch["copies"]
        and sum(x[2] < x[1] for x in lengths) == branch["rejections"]
        and sum(x[-1] for x in lengths) == branch["queued"],
        "Changed live window counts",
    )
    skipped = data["skipped"]
    trials = data["trials"]
    require(
        set(skipped) <= {"copy", "boundary"}
        and all(natural(v) and v > 0 for v in skipped.values())
        and skipped.get("copy", 0) == sum(lengths[i][0] for i in expected)
        and sum(skipped.values()) + len(trials) == len(expected),
        "Missing conditional starts",
    )
    result = []
    last = -1
    for j, trial in enumerate(trials):
        require(
            set(trial) == {"site", "raw", "extra", "first", "proof", "times", "kept"}
            and all(
                natural(trial[k]) for k in ("site", "raw", "extra", "first", "proof")
            )
            and trial["proof"] == 124
            and trial["first"] == (3 if j % 2 == int(reverse) else 6)
            and vector(trial["kept"], 2)
            and max(trial["kept"]) <= 3
            and len(trial["times"]) == 2
            and all(vector(z, 4) and min(z) > 0 for z in trial["times"]),
            "Unproven or incomplete deep timing",
        )
        i = trial["site"]
        require(
            i > last and i in expected and lengths[i][0] == 0, "Unexpected depth trial"
        )
        last = i
        gain = trial["extra"]
        size = lengths[i][-1]
        require(
            size == lengths[i][2] + 1
            and 0 <= gain <= 3
            and (not gain or size == 4)
            and size <= trial["raw"] <= 7
            and min(trial["raw"], sum(v[-1] for v in lengths[i:])) == size + gain,
            "Impossible additional progress",
        )
        a, b = trial["times"]
        result.append(
            (expected[i], gain, sum(b) - sum(a), sum(a[:2]), sum(b[:2]), sum(a), sum(b))
        )
    return result


def combine(one, two):
    for key in ("lengths", "skipped"):
        require(one[key] == two[key], "Changed trigger exposure")
    for a, b in zip(one["trials"], two["trials"], strict=True):
        require(
            all(a[k] == b[k] for k in ("site", "raw", "extra", "kept")),
            "Changed deep acceptance",
        )


def depth(rows, base, trace, flipped=None, *, reverse=False):
    tasks = {}
    total = Counter()
    skips = Counter()
    all_windows = []
    suite, variant = ("depthflip", "F") if reverse else ("depthcost", "E")
    if flipped is not None:
        require(len(flipped) == len(rows), "Missing reversed request")
    for idx, (row, a, t) in enumerate(zip(rows, base, trace, strict=True)):
        validate(row, a, suite, variant, 0, ["branch"])
        b = row["branch"]
        require(
            set(b) == TRACE | {"depth"}
            and all(
                type(b[k]) is type(t["branch"][k]) and b[k] == t["branch"][k]
                for k in TRACE
            ),
            "Changed depth trace",
        )
        sites = windows(b, row["cycles"], reverse=reverse)
        if flipped is not None:
            other = flipped[idx]
            validate(other, a, "depthflip", "F", 0, ["branch"])
            rb = other["branch"]
            require(
                set(rb) == set(b)
                and all(type(rb[k]) is type(b[k]) and rb[k] == b[k] for k in TRACE),
                "Changed reverse trace",
            )
            second = windows(rb, row["cycles"], reverse=True)
            combine(b["depth"], rb["depth"])
            sites = [
                left[:2]
                + tuple((x + y) / 2 for x, y in zip(left[2:], right[2:], strict=True))
                for left, right in zip(sites, second, strict=True)
            ]
        skips.update(b["depth"]["skipped"])
        all_windows.extend(sites)
        q = b["queued"]
        total.update(
            cycles=row["cycles"],
            queued=q,
            sites=len(sites),
            checks=(248 if flipped is not None else 124) * len(sites),
            extra=sum(v[1] for v in sites),
            timed=(4 if flipped is not None else 2) * len(sites),
            ok=int(row["ok"]),
        )
        tasks[row["name"]] = dict(
            queued=q,
            rate=a["t"],
            control=evidence_row(a),
            diagnostic=[evidence_row(row)]
            + ([evidence_row(flipped[idx])] if flipped is not None else []),
            **{
                f"run{n}": budget(q, a["t"], [(v[1], v[2]) for v in sites if v[0] >= n])
                for n in (1, 2, 3)
            },
        )
    agg = {}
    for n in (1, 2, 3):
        tag = f"run{n}"
        group = [s for s in all_windows if s[0] >= n]
        vals = [v[tag] for v in tasks.values()]
        agg[tag] = dict(
            count=len(group),
            gains=[sum(z[1] == i for z in group) for i in range(4)],
            negative_cost=sum(z[2] < 0 for z in group),
            extra_ms=ms(median(z[2] for z in group)),
            first_ms=[ms(median(z[k] for z in group)) for k in (3, 4)],
            pair_ms=[ms(median(z[k] for z in group)) for k in (5, 6)],
            feasible=sum(v["margin_at_25"] >= 0 for v in vals),
            **{
                k: round(median(v[k] for v in vals), 3)
                for k in ("free_pct", "priced_pct", "oracle_pct")
            },
        )
    return dict(totals=total, skips=skips, aggregate=agg, tasks=tasks)


def analyze(root):
    ref = tuple(branch_report.read(BASE))
    branch_report.analyze(*ref)
    controls = read(BASE, "coldmap")
    cold(controls, read(BASE, "hcpair"))
    first, second = read(root, "depthcost"), read(root, "depthflip")
    return dict(
        bulk=layers(read(root, "bulk"), controls[:2]),
        first=depth(first, *ref[:2])["aggregate"],
        reverse=depth(second, *ref[:2], reverse=True)["aggregate"],
        depth=depth(first, *ref[:2], flipped=second),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BASE)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2, allow_nan=False))
