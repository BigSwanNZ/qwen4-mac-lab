"""Summarize a complete verifier replay trace with paired, per-cycle deltas."""

import argparse
import collections
import json
import math
from pathlib import Path
from statistics import median

LABELS = ("moe", "gdn", "qsa", "hc")


def summarize(rows):
    samples = {}
    for row in rows:
        if row["suite"] == "profile":
            if row["name"] in samples or row["cached"] != 0:
                raise ValueError("Duplicate or cached profile")
            samples[row["name"]] = dict(input_tokens=row["p"], phases=[], replays=[])
    if set(samples) != {"zh", "py", "plan", "context390"}:
        raise ValueError("Missing cases")
    for row in rows:
        if row["suite"] != "trace":
            continue
        sample = samples[row["case"]]
        if "replay" in row:
            values = collections.defaultdict(list)
            for key, ms, same, _ in row["replay"]:
                if same is not True or not math.isfinite(ms) or ms <= 0:
                    raise ValueError("Invalid measurement or changed verifier output")
                values[key].append(ms)
            if {k: len(v) for k, v in values.items()} != {
                "full": 10,
                **dict.fromkeys(LABELS, 5),
            }:
                raise ValueError("Missing replay arm")
            full = median(values["full"])
            sample["replays"].append(
                dict(full=full, **{k: full - median(values[k]) for k in LABELS})
            )
        elif row["i"] >= 5 and row["depth"] == 3 and "head" in row and "verify" in row:
            sample["phases"].append({key: row[key] for key in ("verify", "head", "ms")})
    out = {}

    def med(data):
        return {k: round(median(r[k] for r in data), 4) for k in data[0]}

    for key, s in samples.items():
        if not s["phases"]:
            raise ValueError("No steady-state full-depth cycles")
        out[key] = dict(
            input_tokens=s["input_tokens"],
            cycles=len(s["phases"]),
            phase_ms=med(s["phases"]),
        )
        if key in ("zh", "context390"):
            if not s["replays"]:
                raise ValueError("No validated verifier replays")
            out[key].update(
                replays=len(s["replays"]) * 30, marginal_ms=med(s["replays"])
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(
                [json.loads(line) for line in args.trace.read_text().splitlines()]
            ),
            indent=2,
            allow_nan=False,
        )
    )
