"""Check cold prefill tile probes and recompute paired block costs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from branch_report import ms, natural, vector
from bulk_probe import LAYERS
from bulk_report import evidence_row
from joint_report import cold, read
from prefill_report import steps
from rollback_report import BASE, require, validate
from stream_probe import MODES, REPS, schedule


def site_measurement(site, expected, last):
    require(
        set(site) == {"stage", "layer", "chunk", "rows", "proof", "test", "times"}
        and all(natural(site[k]) for k in ("chunk", "rows", "layer"))
        and (site["chunk"], site["rows"], site["layer"], site["stage"]) == expected,
        "Unexpected capture",
    )
    chunk, width, layer, stage = expected
    native, trial = (6, 4) if stage == "experts" else (8, 7)
    require(
        type(site["proof"]) is list
        and len(site["proof"]) == native
        and all(x is True for x in site["proof"]),
        "Native reconstruction failed",
    )
    checks = site["test"]
    require(
        type(checks) is list
        and len(checks) == len(MODES) - 1
        and all(
            type(bits) is list
            and len(bits) == trial
            and all(type(x) is bool for x in bits)
            for bits in checks
        ),
        "Missing tile checks",
    )
    times = site["times"]
    n = len(MODES)
    require(vector(times, n * REPS) and min(times) > 0, "Incomplete timing coverage")
    order = schedule(last * 1000 + chunk * 100 + layer)
    pairs = list(zip(order, times, strict=True))
    reps = [dict(pairs[i : i + n]) for i in range(0, len(times), n)]
    return [
        dict(
            t=median(r[j] for r in reps),
            diff=median(r[j] - r[0] for r in reps),
            bits="".join(str(int(b)) for b in checks[j - 1]) if j else "1" * native,
        )
        for j in range(n)
    ]


def analyze(directory, *, gates=False):
    controls = read(BASE, "coldmap")
    cold(controls, read(BASE, "hcpair"))
    label, key = ("gatecost", "8") if gates else ("streamcost", "7")
    results = read(directory, label)
    groups = defaultdict(list)
    totals = Counter()
    for r, ref in zip(results, controls[:2], strict=True):
        validate(r, ref, label, key, 0, ["layers"])
        widths = steps("a", r["p"])
        last = len(widths) - 1
        expected = [
            (pos, widths[pos], layer, stage)
            for pos in (0, last // 2, last)
            for layer in LAYERS
            for stage in (("gdn",) if gates else ("gdn", "experts"))
        ]
        for record, fields in zip(r["layers"], expected, strict=True):
            values = site_measurement(record, fields, last)
            groups[f"{fields[3]}_{fields[1]}"].append(values)
            totals.update(
                sites=1,
                controls=len(record["proof"]),
                tests=sum(map(len, record["test"])),
                equal=sum(sum(bits) for bits in record["test"]),
                timed=len(record["times"]),
            )
    summary = {}
    for name, sites in groups.items():
        table = {}
        for k, rows in zip(MODES, zip(*sites, strict=True), strict=True):
            table[str(k)] = dict(
                ms=ms(median(r["t"] for r in rows)),
                paired_ms=ms(median(r["diff"] for r in rows)),
                wins=sum(r["diff"] < 0 for r in rows),
                proofs=dict(Counter(r["bits"] for r in rows)),
            )
        summary[name] = table
    return dict(
        totals=totals,
        requests={
            r["name"]: dict(earlier=evidence_row(ref), diagnostic=evidence_row(r))
            for r, ref in zip(results, controls[:2], strict=True)
        },
        stages=summary,
    )


def pairs(rows):
    from gate_path import plan
    from branch_report import percent

    refs = read(BASE, "coldmap")
    cold(refs, read(BASE, "hcpair"))
    by_name = {r["name"]: r for r in refs[:2]}
    groups = defaultdict(dict)
    comparisons = active = 0
    for r, (task, _, rep, mode) in zip(rows, plan(), strict=True):
        ref = by_name[task[0]]
        validate(r, ref, "gatepair", "9", rep, ["mode", "steps"])
        widths = steps("a", r["p"])
        expected = [
            [
                width,
                29 if width == 4096 else 0,
                87 if width == 4096 and mode == "proof" else 0,
            ]
            for width in widths
        ]
        require(
            r["mode"] == mode
            and type(r["steps"]) is list
            and r["steps"] == expected
            and all(vector(step, 3) for step in r["steps"]),
            "Incomplete proved coverage",
        )
        if mode == "proof":
            comparisons += sum(s[-1] for s in expected)
        else:
            if mode == "tile":
                active += sum(s[1] for s in expected)
            groups[r["name"], rep][mode] = r
    require(
        len(groups) == 4
        and all(set(group) == {"stock", "tile"} for group in groups.values()),
        "Missing pair",
    )
    a = [g["stock"] for g in groups.values()]
    b = [g["tile"] for g in groups.values()]

    def total(rows, key):
        return sum(r[key] for r in rows)

    return dict(
        comparisons=comparisons,
        active=active,
        ttft=[round(total(rows, "ttft"), 4) for rows in (a, b)],
        wall=[round(total(rows, "wall"), 4) for rows in (a, b)],
        saved={
            key: percent(1 - total(b, key) / total(a, key)) for key in ("wall", "ttft")
        },
        median_wall_saved=percent(
            median(1 - y["wall"] / x["wall"] for x, y in zip(a, b, strict=True))
        ),
        paired_rate=percent(
            median(y["t"] / x["t"] - 1 for x, y in zip(a, b, strict=True))
        ),
        pairs=[
            dict(
                name=x["name"],
                rep=x["rep"],
                stock=evidence_row(x),
                tile=evidence_row(y),
                saved=percent(1 - y["wall"] / x["wall"]),
            )
            for x, y in zip(a, b, strict=True)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BASE)
    directory = parser.parse_args().directory
    print(
        json.dumps(
            dict(
                tiled=analyze(directory),
                full_controls=analyze(directory, gates=True),
                live=pairs(read(directory, "gatepair")),
            ),
            indent=2,
        )
    )
