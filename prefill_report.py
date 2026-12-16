"""Recompute the cold-document screen and the stricter internal parity gate."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median

WIDTHS = {"a": 4096, "q": 8192}
SIZES = {"cold390": 10596, "cold1200": 32466, "cold2400": 64866}
STAGES = ("scores", "select", "attend")
TILES = {(64, 64), (128, 32), (64, 32)}
EVIDENCE = Path(__file__).resolve().parent / "evidence"


def steps(k, prompt):
    width = WIDTHS[k]
    return [min(width, prompt - 1 - i) for i in range(0, prompt - 1, width)]


def check_timing(row):
    if (
        row["k"] not in WIDTHS
        or SIZES.get(row["name"]) != row["p"]
        or row.get("steps") != steps(row["k"], row["p"])
        or "chunks" in row
        or "boundary" in row
    ):
        raise ValueError("Missing or mixed prefill dispatch evidence")


def _hash(v):
    return isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) is not None


def checkpoints(row):
    """Validate contiguous text positions, including the MTP head's one-row lag."""
    if row["k"] not in WIDTHS or row["p"] != SIZES["cold1200"]:
        raise ValueError("Unknown internal proof")
    chunks = row["chunks"]
    expected = steps(row["k"], row["p"])
    if len(chunks) != len(expected) * 11:
        raise ValueError("Missing QSA chunk")
    result = {}
    start = 0
    for pos, width in enumerate(expected):
        for layer, chunk in enumerate(chunks[pos * 11 : (pos + 1) * 11]):
            before = max(0, start - (layer == 10))
            end = start + width - (layer == 10)
            if (
                chunk["layer"] != layer
                or chunk["before"] != before
                or chunk["rows"] != end - before
                or chunk["after"] != end
                or chunk["index"] != end
                or chunk["rollback"] is not (end == 16384)
                or not _hash(chunk["digest"])
            ):
                raise ValueError("QSA digest, offset or rollback mismatch")
            result[layer, end] = chunk["digest"]
        start += width
    return result


def compare_proof(rows):
    if len(rows) != 2 or {r["k"] for r in rows} != set(WIDTHS):
        raise ValueError("Expected a pair of proof records")
    by_key = {r["k"]: checkpoints(r) for r in rows}
    a, q = by_key["a"], by_key["q"]
    if not q.keys() <= a.keys():
        raise ValueError("Unpaired wide boundary")
    return dict(
        equal=sum(a[key] == q[key] for key in q),
        checked=len(q),
        rollbacks=sum(c["rollback"] for r in rows for c in r["chunks"]),
    )


def boundary_summary(rows):
    """Compare like-for-like 4096-row byte ranges even across an 8192-row call."""
    labels = [
        stage
        for i in range(4)
        for stage in (("gdn", i) if i < 3 else ("qsa", 0), ("experts", i))
    ]

    def summary(r):
        out = {}
        for item in r.get("boundary", []):
            key = item["stage"], item["ordinal"], item["begin"]
            if key in out or not all(_hash(item[x]) for x in ("before", "after")):
                raise ValueError("Duplicate or invalid stage")
            out[key] = item
        if set(out) != {(kind, i, j) for kind, i in labels for j in (0, 4096)}:
            raise ValueError("Missing or unexpected stage")
        return out

    if len(rows) != 2 or {r["k"] for r in rows} != set(WIDTHS):
        raise ValueError("Need both boundary records")
    index = {r["k"]: summary(r) for r in rows}
    return {
        f"{kind}{i}": [
            [
                index["a"][kind, i, j][f] == index["q"][kind, i, j][f]
                for f in ("before", "after")
            ]
            for j in (0, 4096)
        ]
        for kind, i in labels
    }


def trace_summary(traces, timings):
    report = {}
    tiles = Counter()
    from compare import digest
    from cases import cold_document
    from benchmark import INDEX

    if len(traces) != 3 or {r["name"] for r in traces} != set(SIZES):
        raise ValueError("Incomplete trace suite")
    for row in traces:
        name = row["name"]
        ref = next(
            x for x in timings if x["name"] == name and x["k"] == "a" and x["rep"] == 0
        )
        task, _ = cold_document(int(name[4:]))
        if (
            row["suite"] != "prefill"
            or row["k"] != "o"
            or row["p"] != SIZES[name]
            or row["cached"] != 0
            or row["policy"] is not None
            or row["think"] is not False
            or row["greedy"] is not True
            or row["checkpoint_index"] != INDEX
            or row["case_sha256"] != digest(task)
            or row["ok"] is not True
            or row["finish"] != "stop"
            or any(row[f] != ref[f] for f in ("g", "n", "rep", "comparable_sha256"))
        ):
            raise ValueError("Different trace request or reply")
        chunks = row["chunks"]
        if [c["rows"] for c in chunks] != steps("a", row["p"]):
            raise ValueError("Unobserved step")
        total = Counter()
        start = 0
        for c in chunks:
            end = start + c["rows"]
            if [c[k] for k in ("before", "idx_before", "after", "idx_after")] != [
                start,
                start,
                end,
                end,
            ]:
                raise ValueError("Trace offsets")
            cursor = max(start, 2051)
            ops = c["ops"]
            if not ops or len(ops) % 3:
                raise ValueError("Incomplete native trace")
            for i, op in enumerate(ops):
                if (
                    op["phase"] != STAGES[i % 3]
                    or op["rows"] != ops[i // 3 * 3]["rows"]
                    or op["rows"] <= 0
                    or not 0 < op["ms"] < 60000
                ):
                    raise ValueError("Malformed QSA timing")
                total[op["phase"]] += op["ms"]
                if op["phase"] == "attend":
                    if op["offset"] != cursor:
                        raise ValueError("Bad causal offset")
                    cursor += op["rows"]
                probe = start in (4096, 8192) and i == 2
                if ("tiles" in op) != probe:
                    raise ValueError("Missing or extra tile screen")
                if probe:
                    expected = {(k, d, rep) for k, d in TILES for rep in range(4)}
                    for k, d, rep, ms, exact in op["tiles"]:
                        if (
                            (k, d, rep) not in expected
                            or type(exact) is not bool
                            or (ms is None and exact)
                            or (ms is not None and not 0 < ms < 60000)
                            or ((k, d) == (64, 64) and not exact)
                        ):
                            raise ValueError("Invalid replay or failed stock control")
                        expected.remove((k, d, rep))
                        status = (
                            "unavailable"
                            if ms is None
                            else "equal"
                            if exact
                            else "different"
                        )
                        tiles[f"{k}x{d}/{status}"] += 1
                    if expected:
                        raise ValueError("Incomplete tile screen")
            if cursor != end:
                raise ValueError("Sparse operation coverage")
            start = end
        report[name] = {k: round(v, 3) for k, v in total.items()}
    return report, dict(tiles)


def summarize(folder=EVIDENCE):
    from compare import compare

    def read(label):
        path = folder / f"prefill-{label}.ndjson"
        return [json.loads(line) for line in path.read_text().splitlines()]

    timings = read("cold")
    if len(timings) != 12 or {r["suite"] for r in timings} != {"cold"}:
        raise ValueError("Expected exactly twelve timing records")
    main = compare(timings, "a", "q")
    traces, tiles = trace_summary(read("trace"), timings)
    first, second = read("proof"), read("repeat")
    for rows in (first, second):
        if {r["suite"] for r in rows} != {"coldproof"}:
            raise ValueError("Missing prefill proof suite")
        audit = compare(rows, "a", "q")
        if audit["mismatches"] or audit["new_errors"]:
            raise ValueError("Diagnostic changed the public responses")
        for r in rows:
            ref = next(
                t
                for t in timings
                if t["name"] == r["name"] and t["k"] == r["k"] and t["rep"] == 0
            )
            if any(ref[f] != r[f] for f in ("g", "comparable_sha256", "finish", "ok")):
                raise ValueError("Diagnostic changed output")
    repeat = {}
    for k in WIDTHS:
        a, b = [
            checkpoints(next(r for r in rows if r["k"] == k))
            for rows in (first, second)
        ]
        repeat[k] = dict(equal=sum(a[x] == b[x] for x in a), checked=len(a))
    groups = {}
    for name in SIZES:
        rows = [r for r in timings if r["name"] == name]
        pairs = [
            [next(r for r in rows if r["k"] == k and r["rep"] == n) for k in WIDTHS]
            for n in range(2)
        ]

        def sums(field):
            return [sum(p[i][field] for p in pairs) for i in range(2)]

        ttft = sums("ttft")
        wall = sums("wall")
        groups[name] = dict(
            first_seconds=[round(t / 2, 4) for t in ttft],
            total_seconds=[round(t, 4) for t in wall],
            saved_pct=round((1 - wall[1] / wall[0]) * 100, 2),
            decode_pct=round(100 * (median(q["t"] / a["t"] for a, q in pairs) - 1), 2),
        )
    proof = [compare_proof(rows) for rows in (first, second)]
    if not all(
        math.isfinite(x) and x > 0 for g in groups.values() for x in g["first_seconds"]
    ):
        raise ValueError("Invalid first token time")
    stages = boundary_summary(second)
    return dict(
        timing=groups,
        paired=main,
        first_layer_ms=traces,
        tiles=tiles,
        checkpoints=proof,
        repeats=repeat,
        boundary=stages,
        exact=main["parity"]
        and all(r["ok"] for r in timings)
        and all(c["equal"] == c["checked"] for c in [*proof, *repeat.values()])
        and all(all(pair) for values in stages.values() for pair in values),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=EVIDENCE)
    parser.add_argument(
        "--require-exact",
        action="store_true",
        help="Return 1 for changed internal rows or outputs",
    )
    opts = parser.parse_args()
    result = summarize(opts.folder)
    print(json.dumps(result, indent=2))
    if opts.require_exact and not result["exact"]:
        raise SystemExit(1)
