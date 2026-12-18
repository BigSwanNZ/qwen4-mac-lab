"""Recompute the second research cycle from public, synthetic measurements."""

from collections import defaultdict
from pathlib import Path
import json
from statistics import median

from compare import compare, audit, digest
from cases import quality_cases
from benchmark import INDEX
from moe_graph import check_graph
from moe_probe import OPTIONS

ROOT = Path(__file__).resolve().parent / "evidence"


def read(name):
    return [json.loads(x) for x in (ROOT / (name + ".ndjson")).read_text().splitlines()]


def split(rows, baseline, candidate, accept=lambda r: True):
    """Compute paired statistics after the parent suite's integrity checks."""

    def index(k):
        return {(r["name"], r["rep"]): r for r in rows if r["k"] == k and accept(r)}

    x, y = index(baseline), index(candidate)
    if not x or x.keys() != y.keys():
        raise ValueError("Unpaired groups")
    ratios = [y[i]["t"] / x[i]["t"] for i in x]

    def stats(group):
        items = list(group.values())
        return {
            "decode": round(median(r["t"] for r in items), 3),
            "wall": round(sum(r["wall"] for r in items), 4),
            "ttft": round(median(r["ttft"] for r in items), 4),
            "cycles": sum(r["cycles"] for r in items),
            "correct": sum(r.get("ok", False) for r in items)
            if "ok" in items[0]
            else None,
        }

    a, b = stats(x), stats(y)
    return {
        "baseline": baseline,
        "candidate": candidate,
        "pairs": len(x),
        "identical": sum(
            all(x[i][k] == y[i][k] for k in ("comparable_sha256", "g", "finish"))
            for i in x
        ),
        "speed_pct": round((median(ratios) - 1) * 100, 2),
        "faster": sum(t > 1 for t in ratios),
        "wall_saved_pct": round(
            (
                1
                - sum(r["wall"] for r in y.values())
                / sum(r["wall"] for r in x.values())
            )
            * 100,
            2,
        ),
        "before": a,
        "after": b,
    }


def moe_summary(rows):
    if sorted(row["case"] for row in rows) != ["py", "zh"]:
        raise ValueError("Missing MoE workload")
    samples = defaultdict(list)
    n = 0
    for row in rows:
        probes = row["records"]
        if len(probes) < 2 or len(set(r["cycle"] for r in probes)) != len(probes):
            raise ValueError("Missing or duplicate MoE replay")
        for r in probes:
            if r["layers"] != 40 or r["exact"] is not True:
                raise ValueError("Incomplete or changed MoE output")
            expected = {(k, i) for k in OPTIONS for i in range(7)}
            for k, rep, ms in r["measurements"]:
                if (k, rep) not in expected or not 0 < ms < 10000:
                    raise ValueError("Unexpected MoE measurement")
                expected.remove((k, rep))
                samples[k].append(ms)
                n += r["layers"]
            if expected:
                raise ValueError("Incomplete MoE sample")
    return {
        "equal_layer_outputs": n,
        "milliseconds": {k: round(median(v), 4) for k, v in samples.items()},
    }


def sample_summary(rows, variants="ae"):
    expected = {
        (key, q[0]): digest((*q[:2], True, *q[3:]))
        for j, (q, _) in enumerate(quality_cases())
        if j % 6 < 3
        for key in variants
    }
    for r in rows:
        if (
            r["suite"] != "daily"
            or r["case_sha256"] != expected.pop((r["k"], r["name"]), None)
            or r["greedy"] is not False
            or r["think"] is not True
            or r["rep"] != 0
            or r["n"] != 1024
            or r["checkpoint_index"] != INDEX
            or r["cached"] != 0
            or type(r["ok"]) is not bool
            or not 0 < r["g"] <= r["n"]
            or not 0 <= r["ttft"] <= r["wall"] + 0.01
            or not 0 < r["t"] < 100000
        ):
            raise ValueError("Invalid sampled trial")
    if expected:
        raise ValueError("Missing sampled trial")
    out = {}
    for key in variants:
        side = [x for x in rows if x["k"] == key]
        out[key] = dict(
            cases=len(side),
            correct=sum(x["ok"] for x in side),
            truncated=sum(x["finish"] == "length" for x in side),
            tokens=sum(x["g"] for x in side),
            seconds=round(sum(x["wall"] for x in side), 3),
            decode=round(median(x["t"] for x in side), 2),
        )
    return out


def graph_summary(rows):
    if sorted(r["name"] for r in rows) != ["context390", "context71", "zh"]:
        raise ValueError("Missing graph proof")
    for r in rows:
        if r["suite"] != "proof" or r["k"] != "g":
            raise ValueError("Wrong graph candidate")
        check_graph(r["probes"])
    return {
        field: sum(p[field] for r in rows for p in r["probes"])
        for field in ("arrays", "hits")
    }


def evaluate():
    out = {}
    runtime = read("runtime-audit")
    audit(runtime, "a", "e")
    for suite in ("held", "quality", "complete", "context"):
        out["engine/" + suite] = split(runtime, "a", "e", lambda r: r["suite"] == suite)
    installed = read("installed-check")
    compare(installed, "a", "r")
    out["installed-check/all/a"] = split(installed, "a", "r")
    graph = read("moe-graph")
    compare(graph, "a", "g")
    out["moe/held"] = split(graph, "a", "g")
    heads = read("draft-screen")
    for k in "vwz":
        compare(heads, "e", k)
        out["head/" + k] = split(heads, "e", k)
    long = read("long-decode")
    compare(long, "a", "e")
    for n in (1200, 2400):
        out["long/" + str(n)] = split(
            long, "a", "e", lambda r: r["name"] == "context" + str(n)
        )
    for group, families, variant in [
        ("reference-series", ["records", "config", "code"], "y"),
        ("reference-check", ["stack", "window"], "y"),
        ("edit-check", ["stack", "window"], "n"),
        ("edit-series", ["records", "config", "code"], "n"),
    ]:
        rows = read(group)
        for base in ("a", "e"):
            compare(rows, base, variant)
            for family in [*families, "all"]:

                def belongs(r):
                    return family == "all" or r["name"].startswith(family + "-")

                out[f"{group}/{family}/{base}"] = split(rows, base, variant, belongs)
                out[f"{group}/{family}/{base}/warm"] = split(
                    rows,
                    base,
                    variant,
                    lambda r: belongs(r) and not r["name"].endswith("-0"),
                )
    follows = read("prefix-followup")
    for base, candidate in [("a", "l"), ("l", "t")]:
        compare(follows, base, candidate)
        for label in ("doc390", "doc1200"):
            out[f"prefix/{label}/{base}"] = split(
                follows,
                base,
                candidate,
                lambda r: (
                    r["name"].startswith(label + "-") and not r["name"].endswith("-0")
                ),
            )
    return out, moe_summary(read("moe-replay"))


if __name__ == "__main__":
    report, moe = evaluate()
    for label, r in report.items():
        print(
            f"{label:38s} {r['identical']:2d}/{r['pairs']:2d} equal | decode {r['speed_pct']:+6.2f}% | wall saved {r['wall_saved_pct']:+6.2f}%"
        )
    print(json.dumps(moe))
    print("Compiled verifier replay", graph_summary(read("moe-proof")))
    print("Sampled, independent draws", sample_summary(read("runtime-sample")))
