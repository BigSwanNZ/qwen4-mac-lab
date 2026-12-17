"""Offline coverage for GPU scheduling, validation and timing separation."""

import random
from pathlib import Path
import unittest

from compare import compare
from experiments import read
from expert_reuse import expected_masks
from reuse_report import (
    evaluate,
    proof_summary,
    summary,
    validate_capture,
    request_summary,
)


class ExpertTests(unittest.TestCase):
    def test_lane_31_and_four_repeats(self):
        rows = [list(range(248, 256)) for _ in range(4)]
        groups = expected_masks(rows, 4)
        self.assertEqual(groups[7], 0x80808080)
        self.assertEqual(sum(bool(x) for x in groups), 8)
        pairs = expected_masks(rows, 2)
        self.assertEqual((pairs[7], pairs[23]), (0x8080, 0x80800000))
        self.assertEqual(expected_masks(rows, 1)[-1], 1 << 31)
        rows[1][3] = 257
        with self.assertRaises(ValueError):
            expected_masks(rows, 4)
        rows[1][3] = 248
        with self.assertRaises(ValueError):
            expected_masks(rows, 4)

    def test_membership_and_slot_preservation(self):
        rng = random.Random(928)
        for experts in (8, 12, 32, 256):
            for _ in range(25):
                rows = [rng.sample(range(experts), 8) for _ in range(4)]
                flat = sum(rows, [])
                for cap in (1, 2, 4):
                    masks = expected_masks(rows, cap)
                    self.assertEqual(len(masks), 32)
                    seen, order = 0, []
                    for i, x in enumerate(masks):
                        if not x:
                            continue
                        slots = [j for j in range(32) if x & (1 << j)]
                        self.assertLessEqual(len(slots), cap)
                        self.assertEqual(len({flat[j] for j in slots}), 1)
                        self.assertEqual(x & seen, 0)
                        seen |= x
                        if cap == 1:
                            order.append((flat[slots[0]], slots[0]))
                        else:
                            self.assertEqual(slots[0], i)
                    self.assertEqual(seen, 2**32 - 1)
                    self.assertEqual(order, sorted(order))

    def test_complete_real_replays(self):
        results = evaluate(Path(__file__).resolve().parents[1] / "evidence")
        self.assertEqual(len(results["replays"]), 4)
        self.assertEqual(sum(r["checked_arrays"] for r in results["replays"]), 371520)
        self.assertEqual(results["proof"]["snapshots"], 25)
        self.assertEqual(results["proof"]["rollback_arrays"], 2550)
        for name in ("held", "quality", "complete", "context", "paircheck"):
            item = results["requests"][name]
            self.assertEqual(item["identical"], item["pairs"])
            self.assertFalse(item["new_errors"])

    def test_missing_or_silent_computation(self):
        for key, val in (
            ("maps", 0),
            ("layers", 39),
            ("exact", False),
            ("run", 2),
            ("occurrences", [1280, 0, 0, 1]),
            ("checked_bindings", 119),
        ):
            sample = read("moe-reuse-3")[0]["records"][0]
            sample[key] = val
            with self.assertRaises(ValueError):
                validate_capture(sample, 3)
        for kind in ("nan", "missing", "reordered", "duplicate"):
            sample = read("moe-reuse-1")[0]["records"][0]
            jobs = sample["measurements"]
            if kind == "nan":
                jobs[0][-1] = float("nan")
            if kind == "missing":
                jobs.pop()
            if kind == "reordered":
                jobs.reverse()
            if kind == "duplicate":
                jobs[1] = jobs[0]
            with self.assertRaises(ValueError):
                validate_capture(sample, 1)
        rows = read("moe-reuse-0")
        rows[0]["records"][1]["cycle"] = 3
        with self.assertRaises(ValueError):
            summary(rows, 0)

    def test_fail_closed_on_missing_rollback(self):
        for key, value in (
            ("offset_pairs", 9),
            ("accepted", 3),
            ("arrays", 103),
            ("hits", 39),
            ("rollback_arrays", 0),
        ):
            rows = read("moe-pair-proof")
            rows[0]["probes"][0][key] = value
            with self.assertRaises(ValueError):
                proof_summary(rows)
        with self.assertRaises(ValueError):
            proof_summary(read("moe-pair-proof")[:2])

    def test_no_timing_from_unpatched_or_traced_worker(self):
        rows = read("moe-pair-fresh")
        next(r for r in rows if r["k"] == "P")["expert_kernel"] = None
        with self.assertRaises(ValueError):
            compare(rows, "a", "P")
        with self.assertRaises(ValueError):
            request_summary(
                read("moe-pair-audit"),
                read("moe-pair-fresh")[::-1],
                read("moe-pair-sample"),
            )
        rows = read("moe-pair-sample")
        rows[0]["records"] = []
        with self.assertRaises(ValueError):
            request_summary(read("moe-pair-audit"), read("moe-pair-fresh"), rows)
