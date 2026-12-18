"""Audit graph submission, projection storage, Q6 down and Q8 mixer trials."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import branch_report
from branch_replay import SITES
from branch_report import TRACE, ms, natural, vector
import dispatch_probe
import down_rows
import mixer_rows
from joint_report import online, read
from rollback_report import BASE, require, validate
import traffic


def routes(d, cycles, copies):
    require(
        set(d) == {"geometry", "read", "routes", "sites"}, "Unexpected traffic fields"
    )
    geometry = [
        {
            k: [spec[i], *traffic.size(k)]
            for k, spec in traffic.FAMILIES.items()
            if spec[i]
        }
        for i in range(2)
    ]
    require(
        d["geometry"] == geometry
        and all(vector(v, 4) for g in d["geometry"] for v in g.values()),
        "Unverified matrix storage",
    )
    require(vector(d["read"], traffic.SAMPLES) and min(d["read"]) > 0, "Invalid read")
    rows = d["routes"]
    require(
        type(rows) is list and len(rows) == cycles and rows.count(None) == copies,
        "Missing routing window",
    )
    previous = 0
    totals = Counter()
    for item in rows:
        if item is None:
            previous = 0
            continue
        require(vector(item, 27) and sum(item[2:]) == 40, "Invalid layer histogram")
        adjacent, common, *hist = item
        unique = sum(i * n for i, n in enumerate(hist, 8))
        lo = sum(max(i, 16) * n for i, n in enumerate(hist, 8))
        hi = sum(min(2 * i, 32) * n for i, n in enumerate(hist, 8))
        require(
            lo <= adjacent <= hi and common <= min(unique, previous),
            "Inconsistent expert counts",
        )
        totals.update(
            windows=1,
            unique=unique,
            adjacent=adjacent,
            transitions=int(previous > 0),
            common=common,
        )
        previous = unique
    return totals


def storage(counts, readings):
    # Each sample times eight dependent passes over the packed projection.
    rate = median(traffic.size("vocabulary")[0] * traffic.PASSES / t for t in readings)
    slots = 4 * 40 * 8
    unique = counts["unique"] / counts["windows"]
    adjacent = counts["adjacent"] / counts["windows"]

    def scenario(reuse, draft=False):
        families = Counter()
        breakdown = [0.0] * 3
        for k, spec in traffic.FAMILIES.items():
            n = spec[int(draft)] * (3 if draft else 1)
            if k.startswith("expert."):
                n = reuse
            for i, amount in enumerate(traffic.size(k)):
                families[k.split(".")[0]] += amount * n
                breakdown[i] += amount * n
        return dict(
            MB=round(sum(breakdown) / 1e6, 4),
            weight_scale_bias_MB=[round(x / 1e6, 4) for x in breakdown],
            families_MB={k: round(v / 1e6, 4) for k, v in families.items() if v},
            stream_ms=round(sum(breakdown) / 1e6 / rate, 4),
        )

    return dict(
        totals=dict(counts),
        per_window=dict(
            unique=round(unique, 4), adjacent=round(adjacent, 4), slots=slots
        ),
        overlap_per_transition=round(counts["common"] / counts["transitions"], 4),
        read_samples=len(readings),
        read_GB_s=round(rate, 4),
        four=scenario(unique),
        two=scenario(adjacent),
        no_sharing=scenario(slots),
        draft_slots=scenario(32, True),
    )


def proof(c, module):
    dispatch = module is dispatch_probe
    require(
        natural(c["site"])
        and set(c) == {"site", "times", "proof", "calls" if dispatch else "prefixes"},
        "Unexpected replay fields",
    )
    if dispatch:
        expected = [[208, 8, 0] for _ in module.ARMS[1:]]
        extra = []
        require(
            c["calls"] == [[len(module.boundary_ids(arm)), 0, 0] for arm in module.ARMS]
            and all(vector(x, 3) for x in c["calls"]),
            "Unverified submission policy",
        )
    else:
        local = 803 if module is mixer_rows else 200
        expected = [[208, 8, 0]] + [[208, 8, local] for _ in module.ARMS[1:]]
        extra = [[count, 208, 8, local] for count in (0, 2, 3) for _ in module.PREFIXES]
        require(
            c["prefixes"] == extra and all(vector(x, 4) for x in c["prefixes"]),
            "Missing commit or local proof",
        )
    require(
        c["proof"] == expected and all(vector(x, 3) for x in c["proof"]),
        "Missing state, draft or layer checks",
    )
    return 216 * (len(expected) + len(extra)), sum(x[-1] for x in expected + extra)


def timed(c, module):
    arms = module.ARMS
    width = len(arms)
    dispatch = module is dispatch_probe
    times = c["times"]
    require(
        type(times) is list and len(times) == width * module.REPS, "Incomplete timing"
    )
    ordered = list(zip(module.schedule(c["site"]), times, strict=True))
    for name, t in ordered:
        require(vector(t, 5 if dispatch else 4) and min(t[:4]) > 0, "Bad timing")
        if dispatch:
            require(
                t[4] <= t[0] and (t[4] > 0) == (name in ("middle", "late")),
                "Wrong pause",
            )
    groups = [dict(ordered[i : i + width]) for i in range(0, len(ordered), width)]
    require(all(set(g) == set(arms) for g in groups), "Unbalanced controls")

    def interval(g, arm):
        t = g[arm]
        chain = sum(t[:4])
        return (
            t[0],
            t[1],
            sum(t[:2]),
            chain,
            chain - sum(g[arms[0]][:4]),
            chain - sum(g["mirror"][:4]),
            t[4] if dispatch else 0,
        )

    return {
        a: [median(v) for v in zip(*(interval(g, a) for g in groups), strict=True)]
        for a in arms
    }


def request_summary(rows):
    return dict(
        ttft=round(median(r["ttft"] for r in rows), 4),
        tok_s=round(median(r["t"] for r in rows), 4),
        seconds=round(sum(r["wall"] for r in rows), 4),
        tokens=sum(r["g"] for r in rows),
        reasoning=sum(r["rea"] for r in rows),
        ok=sum(r["ok"] for r in rows),
    )


def replay(rows, refs, trace, module):
    dispatch = module is dispatch_probe
    suite, key, field = {
        dispatch_probe: ("dispatch", "A", "dispatch"),
        down_rows: ("downrows", "C", "joint"),
        mixer_rows: ("mixer", "I", "joint"),
    }[module]
    totals = Counter()
    counts = Counter()
    readings = []
    sites = []
    for row, a, t in zip(rows, refs, trace, strict=True):
        validate(row, a, suite, key, 0, ["branch"])
        b = row["branch"]
        require(
            set(b) == TRACE | {field}
            and all(
                type(b[k]) is type(t["branch"][k]) and b[k] == t["branch"][k]
                for k in TRACE
            ),
            "Changed trajectory",
        )
        captures = b[field]
        if dispatch:
            counts.update(routes(captures, a["cycles"], b["copies"]))
            readings.extend(captures["read"])
            captures = captures["sites"]
        require(
            [c["site"] for c in captures] == [i for i in SITES if i < a["cycles"]],
            "Incorrect replay sites",
        )
        totals["cycles"] += a["cycles"]
        for c in captures:
            states, local = proof(c, module)
            sites.append(timed(c, module))
            totals.update(sites=1, states=states, local=local, timed=len(c["times"]))
    keys = (
        "submit_ms",
        "remaining_ms",
        "decision_ms",
        "chain_ms",
        "delta_ms",
        "vs_mirror_ms",
        "stall_ms",
    )
    arms = {}
    for arm in module.ARMS:
        samples = [s[arm] for s in sites]
        values = [ms(median(v)) for v in zip(*samples, strict=True)]
        arms[arm] = dict(
            zip(keys, values, strict=True), wins=sum(s[4] < 0 for s in samples)
        )
    result = dict(totals=dict(totals), instrumented=request_summary(rows), arms=arms)
    if dispatch:
        result["storage"] = storage(counts, readings)
    return result


def analyze(directory):
    reference = tuple(branch_report.read(BASE))
    needed = branch_report.analyze(*reference)["required_ms"]
    base, trace = reference[:2]
    return dict(
        required_ms=needed,
        reference=request_summary(base),
        dispatch=replay(read(directory, "dispatch"), base, trace, dispatch_probe),
        downrows=replay(read(directory, "downrows"), base, trace, down_rows),
        mixer=replay(read(directory, "mixer"), base, trace, mixer_rows),
        mixpair=online(read(directory, "mixpair"), mixer=True),
        mixseeds=online(read(directory, "mixseeds"), mixer=True, seeded=True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BASE)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
