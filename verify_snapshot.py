"""Recompute the release results from public synthetic-request measurements."""

import json
from pathlib import Path

from compare import compare

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "initial": "held",
    "short": "quality",
    "natural": "complete",
    "long": "context",
    "repeat": "held",
}


def check():
    rows = json.loads((ROOT / "evidence/m3-ultra.json").read_text())
    if set(rows) != set(GROUPS):
        raise ValueError("Missing or unexpected trial group")
    summaries = {}
    for label, expected in GROUPS.items():
        summary = compare(rows[label])
        if (
            summary["suite"] != expected
            or summary["results"]["u"]["policy"] != "fast-start"
        ):
            raise ValueError("Invalid campaign")
        summaries[label] = summary
    return summaries


if __name__ == "__main__":
    for label, summary in check().items():
        a, b = (summary["results"][k] for k in "au")
        print(
            f"{label:9s} {summary['pairs']} pairs | matched {summary['pairs'] - len(summary['mismatches'])} | "
            f"decode {summary['median_speed_pct']:+.2f}% | {summary['faster']} wins | "
            f"{a['seconds']:.2f} -> {b['seconds']:.2f} s | scored {a['correct']} -> {b['correct']}"
        )
