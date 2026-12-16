"""Compare complete, paired Qwen4 benchmark suites. Uses only the standard library."""

import argparse
import hashlib
import json
import math
import re
import statistics as stats
from pathlib import Path

from benchmark import INDEX, jobs
from cases import OPEN, COMPLETE, quality_cases, longjob
from schedule_qwen4 import POLICIES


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


def compare(rows, baseline="a", candidate="u"):
    if baseline == candidate or not {baseline, candidate} <= set("abcdefium"):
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
        if r["k"] == "m":
            if type(r.get("mask_active")) is not bool:
                raise ValueError("Missing mask activation evidence")
            if (
                suite in ("smoke", "held", "complete", "recheck")
                and not r["mask_active"]
            ):
                raise ValueError("Expected Metal path did not execute")
            if suite == "context" and r["mask_active"]:
                raise ValueError("Unexpected Metal mask in a long context")
        if r["cached"] != 0 or r["checkpoint_index"] != INDEX:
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
        if suite in ("quality", "context") and type(r.get("ok")) is not bool:
            raise ValueError("Missing quality judgement")
        if suite in ("held", "context", "recheck", "smoke"):
            if r["finish"] != "length" or r["g"] != r["n"]:
                raise ValueError("Unexpected generation length")
        if suite in ("complete", "quality") and r["finish"] not in (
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
            correct=sum(r["ok"] for r in side.values())
            if suite in ("quality", "context")
            else None,
        )

    return dict(
        suite=suite,
        baseline=baseline,
        candidate=candidate,
        pairs=len(a),
        parity=not mismatches and not regressions,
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
