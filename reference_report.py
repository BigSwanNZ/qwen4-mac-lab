"""Validate the installed-engine reference experiments without MLX or model weights."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from compare import compare
from cases import mixed_jobs, series
from experiments import ROOT, split, sample_summary
from route_trace import FIELDS
from reference_draft import WindowGate


def check_trace(row):
    """Reconcile dispatches with runtime counters and replay the cutoff online."""
    trace = row["trace"]
    windows = trace["windows"]
    boundaries = dict(trace["boundaries"])
    if (
        len(windows) != row["cycles"]
        or len(boundaries) != len(trace["boundaries"])
        or any(
            type(i) is not int
            or not 1 <= i <= len(windows)
            or type(width) is not int
            or width not in (0, *range(3, 16))
            for i, width in boundaries.items()
        )
    ):
        raise ValueError("Invalid verifier or boundary count")
    stats = SimpleNamespace(copy_drafted=0, copy_accepted=0)
    gate = WindowGate() if row["k"] == "s" else None
    head_tested = head_accepted = committed = references = proposed = 0
    for i, (source, width, accepted, ms) in enumerate(windows, start=1):
        if (
            source not in ("head", "copy", "ref")
            or type(width) is not int
            or not 1 <= width <= 15
            or (source == "head" and width != 3)
            or (source == "ref" and width < 3)
            or type(accepted) is not int
            or not 0 <= accepted <= width
            or not math.isfinite(ms)
            or ms <= 0
        ):
            raise ValueError("Invalid dispatch")
        if i - 1 in boundaries and source != "head":
            raise ValueError("A cache boundary must restart with the native head")
        if source == "ref":
            references += 1
            proposed += width
            if gate:
                if gate.remaining:
                    raise ValueError("Reference dispatch during cooldown")
                gate.arm(stats, width)
        if source == "head":
            # Runtime depth stats stop at the first rejected position.
            head_tested += min(accepted + 1, width)
            head_accepted += accepted
        else:
            stats.copy_drafted += width
            stats.copy_accepted += accepted
        committed += accepted + 1
        if gate:
            gate.advance(stats, accepted + 1)
        if boundaries.get(i):
            if gate and gate.remaining:
                raise ValueError("Reference proposal during cooldown")
            references += 1
            proposed += boundaries[i]
    if gate and gate.cutoffs != row["cutoffs"]:
        raise ValueError("Online cutoff count differs from replay")
    # A terminal boundary can enqueue an extra bonus *after* the stop token.
    # It is never emitted. All earlier boundaries add exactly one output.
    initial, drafts, bonuses, corrections = trace["emits"]
    consumed = bonuses + corrections - len(windows)
    if (
        not len(boundaries) - int(len(windows) in boundaries)
        <= consumed
        <= len(boundaries)
        or drafts != head_accepted + stats.copy_accepted
        or corrections != sum(n > x for _, n, x, _ in windows)
        or trace["copy"] != [stats.copy_drafted, stats.copy_accepted]
        or trace["head"] != [head_tested, head_accepted]
        or sum(trace["emits"]) != row["g"] + 1
        or initial + committed + consumed != row["g"] + 1
        or references != row.get("ref_windows", 0)
        or proposed != row.get("reference_proposed", 0)
    ):
        raise ValueError("Trace does not reconcile with runtime counters")


def summarize_windows(rows):
    """Charge host cycle duration to the verified source, including the next draft."""
    groups = defaultdict(list)
    discarded = 0
    for row in rows:
        check_trace(row)
        discarded += sum(width > 0 for _, width in row["trace"]["boundaries"])
        family, idx = row["name"].split("-")
        if idx == "0":
            continue
        for src, width, accepted, ms in row["trace"]["windows"]:
            groups[f"{family}/{row['k']}/{src}/{width}"].append((width, accepted, ms))
    results = {}
    for key, data in sorted(groups.items()):
        total = sum(n for n, _, _ in data)
        hits = sum(x for _, x, _ in data)
        results[key] = dict(
            windows=len(data),
            rows=total,
            accepted=hits,
            unused=total - hits,
            ms_per_commit=round(sum(t for _, _, t in data) / (len(data) + hits), 4),
        )
    return dict(boundary_replacements=discarded, changes=results)


def paired(rows, suite):
    variants = "ar" if suite == "series" else "ars"
    if {r["suite"] for r in rows} != {suite} or {r["k"] for r in rows} != set(variants):
        raise ValueError("Wrong trial")
    for k in variants[1:]:
        if not compare(rows, "a", k)["parity"]:
            raise ValueError("Changed message or quality regression")
    if suite == "series":
        for variant in variants:
            if [r["name"] for r in rows if r["k"] == variant] != [
                q[0] for q in series()
            ]:
                raise ValueError("Unexpected reference family order")
        return
    for r in rows:
        i = int(r["name"][-1])
        if i and r["k"] in "rs":
            related = not r["name"].startswith("varied-")
            if r["reference_used"] != related:
                raise ValueError("Expected reference use only on related jobs")
    order = []
    for rep in range(2 if suite == "mixed" else 1):
        for j, (q, _) in enumerate(mixed_jobs()):
            pos = j % 3
            sequence = variants[pos:] + variants[:pos]
            for key in sequence if not rep else sequence[::-1]:
                order.append((key, q[0], rep))
    if [(r["k"], r["name"], r["rep"]) for r in rows] != order:
        raise ValueError("Incorrect seed order or worker rotation")


def sampled(rows):
    info = sample_summary(rows, "as")
    for r in rows:
        if (
            "trace" in r
            or not math.isfinite(r["wall"])
            or r["wall"] <= 0
            or r["finish"] not in ("stop", "tool_calls", "length")
            or (r["finish"] == "length" and r["ok"])
        ):
            raise ValueError("Invalid sampled timing")
        if r["k"] == "s" and (
            r["sample_bypass"] is not True
            or r["reference_ready"] is not False
            or r["reference_used"] is not False
            or r["reference_proposed"] != 0
            or r["ref_windows"] != 0
            or r["cutoffs"] != 0
            or r["gate"] is not None
        ):
            raise ValueError("Sampled request did not bypass the seeded extension")
    for k, group in info.items():
        group["ttft"] = median(r["ttft"] for r in rows if r["k"] == k)
    return info


def routing(discovery, rows):
    # Align the separate observation run with the exact unmodified reference paths.
    paired([r for r in discovery if r["k"] == "a"] + rows, "series")
    baseline = {r["name"]: r["trace"] for r in discovery if r["k"] == "r"}
    summary = defaultdict(Counter)
    for r in rows:
        check_trace(r)
        trace = r["trace"]
        other = baseline[r["name"]]
        if [x[:3] for x in trace["windows"]] != [
            x[:3] for x in other["windows"]
        ] or trace["boundaries"] != other["boundaries"]:
            raise ValueError("Different verify path in route trace")
        expected = Counter(f"{src}/{w}" for src, w, _, _ in trace["windows"])
        if set(trace["routes"]) != set(expected):
            raise ValueError("Incomplete route observations")
        for label, values in trace["routes"].items():
            calls, slots, pairs, unique, kept, size, pair_b, unique_b, kept_b = values
            width = int(label.split("/")[1])
            if (
                any(type(x) is not int or x <= 0 for x in values)
                or calls != 40 * expected[label]
                or slots != calls * (width + 1) * 8
                or not 8 * calls <= kept <= unique <= pairs <= slots
                or not kept_b <= unique_b <= pair_b <= size
                or (pairs == slots) != (pair_b == size)
            ):
                raise ValueError("Inconsistent routing footprint")
            counts = dict(zip(FIELDS, values))
            summary[label].update(counts)
            if r["name"].endswith("-0") and label == "head/3":
                summary["seeds/head/3"].update(counts)
    for group in summary.values():
        for key in ("pair", "unique", "retained"):
            group[f"{key}_saved_pct"] = round(
                100 * (1 - group[key + "_bytes"] / group["bytes"]), 3
            )
    return summary


def result(rows):
    paired(rows, "mixed")
    report = {}
    for label, test in [
        ("all", lambda row: True),
        ("first", lambda row: row["rep"] == 0),
        ("repeat", lambda row: row["rep"] == 1),
        ("seed", lambda row: row["name"].endswith("-0")),
        ("ring", lambda row: row["name"].startswith("ring-")),
        ("counts", lambda row: row["name"].startswith("counts-")),
        ("varied", lambda row: row["name"].startswith("varied-")),
        ("long", lambda row: row["name"] == "varied-2"),
        ("short", lambda row: row["name"] in {"varied-0", "varied-1", "varied-3"}),
    ]:
        for a, b in ("ar", "as", "rs"):
            report[f"{label}/{a}-{b}"] = split(rows, a, b, test)
    return dict(
        pairs=report,
        per_task={
            name: split(rows, "a", "s", lambda r: r["name"] == name)
            for name in sorted({r["name"] for r in rows})
        },
        cutoffs=sum(r.get("cutoffs", 0) for r in rows),
        passed_cases=sum(
            all(r["ok"] for r in rows if r["name"] == name)
            for name in {r["name"] for r in rows}
        ),
    )


def evaluate(root=ROOT):
    def read(name):
        return list(
            map(json.loads, (root / f"gate-{name}.ndjson").read_text().splitlines())
        )

    discovery, trace, timed = map(read, ("discovery", "trace", "mixed"))
    paired(discovery, "series")
    paired(trace, "mixedtrace")
    timings = result(timed)
    indexed = {(r["k"], r["name"]): r for r in trace}
    for r in timed:
        t = indexed[r["k"], r["name"]]
        if any(
            r.get(key) != t.get(key)
            for key in (
                "comparable_sha256",
                "g",
                "p",
                "ok",
                "cycles",
                "cutoffs",
                "ref_windows",
                "reference_proposed",
            )
        ):
            raise ValueError("Timed and diagnostic paths differ")
    return dict(
        discovery=summarize_windows(discovery),
        diagnostics=summarize_windows(trace),
        timed=timings,
        sampled=sampled(read("sample")),
        routes=routing(discovery, read("routes")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=ROOT)
    print(json.dumps(evaluate(p.parse_args().dir), indent=2))
