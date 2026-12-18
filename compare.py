"""Compare complete, paired Qwen4 benchmark suites. Uses only the standard library."""

import argparse
import hashlib
import json
import math
import re
import statistics as stats
from pathlib import Path

from benchmark import INDEX, HEADS, jobs
from cases import (
    coding_series,
    mixed_jobs,
    pair_jobs,
    sparse_jobs,
    cold_document,
    followup,
    series,
    OPEN,
    COMPLETE,
    quality_cases,
    longjob,
)
from schedule_qwen4 import POLICIES
from reference_draft import GATE_ID
from prefill_report import boundary_summary, check_timing, compare_proof

SCORED = frozenset(
    (
        "quality",
        "context",
        "longdecode",
        "followup",
        "refcheck",
        "mixed",
        "mixedtrace",
        "paircheck",
        "sparsepair",
        "cold",
        "coldproof",
    )
)


def digest(task):
    return hashlib.sha256(
        json.dumps(task, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def design(suite):
    """Expected cases keyed by name and repeat number."""
    if suite == "held":
        tasks, limit, reps = OPEN, 256, 2
    elif suite == "complete":
        tasks, limit, reps = COMPLETE, 2048, 1
    elif suite == "quality":
        tasks, limit, reps = [q for q, _ in quality_cases()], 128, 1
    elif suite in ("cold", "coldproof"):
        proof = suite == "coldproof"
        tasks = [cold_document(n)[0] for n in ((1200,) if proof else (390, 1200, 2400))]
        limit, reps = 192, 1 if proof else 2
    elif suite == "followup":
        tasks, limit, reps = (
            [followup(n, i)[0] for n in (390, 1200) for i in range(4)],
            192,
            1,
        )
    elif suite == "sparsepair":
        return {
            (q[0], i): (digest(q), q[2], limit)
            for q, limit, _ in sparse_jobs()
            for i in range(2)
        }
    elif suite == "paircheck":
        tasks, limit, reps = [q for q, _ in pair_jobs()], 1792, 2
    elif suite in ("mixed", "mixedtrace"):
        tasks = [q for q, _ in mixed_jobs()]
        limit, reps = 1792, 2 if suite == "mixed" else 1
    elif suite == "refcheck":
        tasks, limit, reps = [q for q, _ in coding_series()], 1792, 1
    elif suite == "series":
        tasks, limit, reps = list(series()), 1280, 1
    elif suite == "longdecode":
        tasks, limit, reps = [longjob(1200), longjob(2400)], 768, 2
    elif suite == "context":
        tasks, limit, reps = [longjob(390)], 256, 3
    elif suite == "recheck":
        tasks, limit, reps = [OPEN[6]], 256, 6
    elif suite == "smoke":
        tasks, limit, reps = [jobs[0]], 96, 1
    else:
        raise ValueError("The parity test accepts deterministic suites only")
    return {(q[0], i): (digest(q), q[2], limit) for q in tasks for i in range(reps)}


def p90(items):
    return sorted(items)[math.ceil(0.9 * len(items)) - 1]


def check_grouped(row):
    hits = row["grouped"]
    if (
        row["suite"] not in ("sparsepair", "daily", "quality", "complete")
        or not isinstance(hits, dict)
        or set(hits) != {"4", "8"}
    ):
        raise ValueError("Missing sparse worker evidence")
    if any(type(v) is not int or v < 0 or v % 10 for v in hits.values()):
        raise ValueError("Partial sparse window")
    available = max(row["cycles"] - 1, 0) * 10
    count = sum(hits.values())
    if count > available or (
        count and (not row["greedy"] or row["p"] + row["g"] < 2048)
    ):
        raise ValueError("Unexpected sparse activation")
    if (
        row["suite"] == "sparsepair"
        and row["p"] >= 2052
        and (not count or count != available)
    ):
        raise ValueError("Missing grouped sparse windows")


def compare(rows, baseline="a", candidate="u"):
    if baseline == candidate or not {baseline, candidate} <= set(
        "abcdefgiumrynsltqPV"
    ) | set(HEADS):
        raise ValueError("Choose two different supported variants")
    if not rows or len({r["suite"] for r in rows}) != 1:
        raise ValueError("Pass exactly one non-empty suite")
    suite = rows[0]["suite"]
    expected = design(suite)
    sides = {baseline: {}, candidate: {}}
    for r in rows:
        if r["k"] not in sides:
            continue
        side = sides[r["k"]]
        key = r["name"], r["rep"]
        if key in side or key not in expected:
            raise ValueError("Duplicate or unexpected case")
        if (r["case_sha256"], r["think"], r["n"]) != expected[key] or r[
            "greedy"
        ] is not True:
            raise ValueError("Case or generation settings changed")
        if suite == "cold":
            check_timing(r)
        if r["k"] == "q" and suite not in ("cold", "coldproof"):
            raise ValueError("Wide step outside cold trial")
        mixed = suite in ("mixed", "mixedtrace")
        if r["k"] == "s" and not mixed:
            raise ValueError("Gated references outside mixed trial")
        if mixed and (r["k"] not in "ars" or ("trace" in r) != (suite == "mixedtrace")):
            raise ValueError("Unexpected variant or trace setting")
        if mixed or suite in ("series", "refcheck"):
            if (not mixed and r.get("changed_input_present") is not True) or r[
                "finish"
            ] != "stop":
                raise ValueError("Incomplete or stale answer on a changed job")
            if r["k"] in "ryns":
                seed = r["name"].endswith("-0")
                spans = r.get("ref_windows")
                proposed = r.get("reference_proposed")
                if r["k"] == "n" and (
                    r.get("edit_mode") not in (("off",) if seed else ("active", "skip"))
                    or (r["edit_mode"] == "skip" and r.get("reference_used"))
                ):
                    raise ValueError("Inconsistent edit marker")
                if (
                    type(spans) is not int
                    or type(proposed) is not int
                    or type(r["cycles"]) is not int
                    or not 0 <= spans <= r["cycles"]
                    or not 3 * spans <= proposed <= 15 * spans
                    or r.get("reference_used") is not bool(spans)
                    or r.get("reference_ready") is not (not seed)
                    or (seed and r["reference_used"])
                ):
                    raise ValueError("Invalid reference isolation evidence")
                if r["k"] == "s" and (
                    "gate" not in r
                    or r["gate"] != (None if seed else GATE_ID)
                    or type(r.get("cutoffs")) is not int
                    or not 0 <= r["cutoffs"] <= spans // 6
                ):
                    raise ValueError("Invalid request gate evidence")
        if r["k"] in HEADS:
            if (
                r.get("draft_head") != HEADS[r["k"]]
                or type(r.get("draft_active")) is not bool
            ):
                raise ValueError("Missing draft head evidence")
            if (
                suite in ("held", "recheck", "smoke", "complete")
                and not r["draft_active"]
            ):
                raise ValueError("Draft shortlist never ran")
        if r["k"] == "V":
            check_grouped(r)
        if r["k"] == "P" and r.get("expert_kernel") != "pair-bound":
            raise ValueError("Missing grouped expert kernel activation")
        if r["k"] == "g" and r.get("graph_active") is not True:
            raise ValueError("Expected compiled MoE did not execute")
        if r["k"] == "m":
            if type(r.get("tile_active")) is not bool:
                raise ValueError("Missing tile activation evidence")
            if (
                suite in ("smoke", "held", "complete", "recheck")
                and not r["tile_active"]
            ):
                raise ValueError("Expected Metal path did not execute")
            if suite == "context" and r["tile_active"]:
                raise ValueError("Unexpected Metal tile in a long context")
        if suite == "followup" and r["k"] in "lt":
            if type(r["cached"]) is not int or not 0 <= r["cached"] < r["p"]:
                raise ValueError("Invalid prefix length")
        elif r["cached"] != 0:
            raise ValueError("Unexpected prefix hit")
        if r["checkpoint_index"] != INDEX:
            raise ValueError("Prefix hit or different checkpoint index")
        if (
            any(not math.isfinite(r[f]) or r[f] <= 0 for f in ("wall", "t", "g", "p"))
            or not 0 <= r["ttft"] <= r["wall"] + 0.01
        ):
            raise ValueError("Invalid time or token count")
        if type(r["cycles"]) is not int or r["cycles"] < 1:
            raise ValueError("Missing MTP evidence")
        if not re.fullmatch("[0-9a-f]{64}", r["comparable_sha256"]):
            raise ValueError("Invalid output digest")
        if suite in SCORED and type(r.get("ok")) is not bool:
            raise ValueError("Missing quality judgement")
        if suite in ("held", "context", "recheck", "smoke", "longdecode"):
            if r["finish"] != "length" or r["g"] != r["n"]:
                raise ValueError("Unexpected generation length")
        if suite == "sparsepair":
            reason = "length" if r["name"] == "context390" else "stop"
            if (
                r["k"] not in ("a", "V")
                or r["finish"] != reason
                or r["g"] > r["n"]
                or (reason == "length" and r["g"] != r["n"])
            ):
                raise ValueError("Unexpected sparse trial or truncation")
        if suite == "paircheck" and (r["finish"] != "stop" or r["k"] not in ("a", "P")):
            raise ValueError("Invalid expert holdout")
        if suite in ("complete", "quality", "followup", "cold", "coldproof") and r[
            "finish"
        ] not in (
            "stop",
            "tool_calls",
        ):
            raise ValueError("Truncated completion")
        side[key] = r
    for k, side in sides.items():
        if side.keys() != expected.keys():
            raise ValueError("Incomplete comparison")
        settings = {r["policy"] for r in side.values()}
        if len(settings) != 1 or not settings <= (
            set(POLICIES) if k in "ui" else {None}
        ):
            raise ValueError("Missing or mixed scheduler policies")
    a, b = sides[baseline], sides[candidate]
    mismatches = []
    regressions = []
    ratios = []
    latencies = []
    for idx, x in a.items():
        y = b[idx]
        if x["p"] != y["p"]:
            raise ValueError("Input tokenization changed")
        if any(x[f] != y[f] for f in ("finish", "g", "comparable_sha256")):
            mismatches.append(idx)
        if x.get("ok") and not y.get("ok"):
            regressions.append(idx)
        ratios.append(y["t"] / x["t"])
        latencies.append(y["wall"] / x["wall"])

    def summary(side):
        times = [r["wall"] for r in side.values()]
        return dict(
            policy=next(iter(side.values()))["policy"],
            seconds=round(sum(times), 5),
            p90_seconds=round(p90(times), 5),
            correct=sum(r["ok"] for r in side.values()) if suite in SCORED else None,
        )

    internal = compare_proof(rows) if suite == "coldproof" else None
    if internal is not None and any("boundary" in r for r in rows):
        observations = boundary_summary(rows)
        internal["boundary_match"] = all(
            all(pair) for values in observations.values() for pair in values
        )
    return dict(
        suite=suite,
        baseline=baseline,
        candidate=candidate,
        pairs=len(a),
        parity=not mismatches
        and not regressions
        and (
            internal is None
            or (
                internal["equal"] == internal["checked"]
                and internal.get("boundary_match", True)
            )
        ),
        **({"internal": internal} if internal else {}),
        mismatches=mismatches,
        new_errors=regressions,
        results={k: summary(v) for k, v in sides.items()},
        median_speed_pct=round((stats.median(ratios) - 1) * 100, 3),
        median_time_pct=round((stats.median(latencies) - 1) * 100, 3),
        faster=sum(r > 1 for r in ratios),
    )


def screen(summary):
    """Only an invitation to validate on separate tasks. Never deploy automatically."""
    if summary["suite"] != "held" or not summary["parity"]:
        return False
    a, b = (summary["results"][summary[k]] for k in ["baseline", "candidate"])
    return (
        summary["median_speed_pct"] >= 3
        and summary["faster"] >= 10
        and b["p90_seconds"] <= a["p90_seconds"] * 1.05
    )


def audit(rows, baseline="a", candidate="u"):
    suites = ("held", "quality", "complete", "context")
    if {r["suite"] for r in rows} != set(suites):
        raise ValueError("Expected a complete four-suite audit")
    summaries = [
        compare([row for row in rows if row["suite"] == suite], baseline, candidate)
        for suite in suites
    ]
    for key in (baseline, candidate):
        if len({group["results"][key]["policy"] for group in summaries}) != 1:
            raise ValueError("Scheduler policy changed across suites")
    return {
        "pairs": sum(s["pairs"] for s in summaries),
        "parity": all(s["parity"] for s in summaries),
        "groups": summaries,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--baseline", default="a")
    p.add_argument("--candidate", default="u")
    p.add_argument(
        "--audit",
        action="store_true",
        help="Check all four deterministic audit suites together",
    )
    args = p.parse_args()
    try:
        check = audit if args.audit else compare
        out = check(
            [
                json.loads(line)
                for line in args.input.read_text().splitlines()
                if line.strip()
            ],
            args.baseline,
            args.candidate,
        )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["parity"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
