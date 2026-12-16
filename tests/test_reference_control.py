"""Offline controls for a synthetic, singleton reference experiment."""

from types import SimpleNamespace
import unittest

from cases import mixed_jobs, score_mixed
from experiments import read
from reference_draft import WindowGate
from reference_report import check_trace, evaluate, paired, routing, sampled
from route_trace import layer_counts


class ControlTests(unittest.TestCase):
    def test_discarded_and_native_copies_do_not_vote(self):
        s = SimpleNamespace(copy_accepted=0, copy_drafted=0)
        gate = WindowGate()
        gate.arm(s, 15)
        gate.advance(s, 4)
        s.copy_drafted += 7
        gate.advance(s, 1)
        self.assertEqual((gate.samples, gate.remaining), (0, 0))
        gate.arm(s, 7)
        s.copy_drafted += 15
        with self.assertRaises(ValueError):
            gate.advance(s, 1)

    def test_cutoff_boundary_reset_and_resume(self):
        s = SimpleNamespace(copy_accepted=0, copy_drafted=0)
        gate = WindowGate()
        for last in (2, 1):
            for width, accepted in zip([7, 7, 7, 7, 7, 5], [4, 3, 3, 3, 3, last]):
                gate.arm(s, width)
                s.copy_drafted += width
                s.copy_accepted += accepted
                gate.advance(s, accepted + 1)
            # 18/40 is exactly 45%, then 17/40 is below the threshold.
            self.assertEqual(gate.remaining, 192 if last == 1 else 0)
            self.assertEqual(gate.samples, 0)
        for _ in range(47):
            gate.advance(s, 4)
        self.assertEqual(gate.remaining, 4)
        gate.advance(s, 4)
        self.assertEqual((gate.remaining, gate.cutoffs), (0, 1))
        self.assertEqual(WindowGate().remaining, 0)

    def test_score_rejects_wrong_values_and_types(self):
        import json

        cases = list(mixed_jobs())
        self.assertEqual(len(cases), 12)
        records = cases[5][1]
        self.assertTrue(score_mixed(json.dumps(records), records))
        stale = cases[4][1]
        self.assertFalse(score_mixed(json.dumps(stale), records))
        data = json.loads(json.dumps(records))
        data[0]["remaining_units"] = float(data[0]["remaining_units"])
        self.assertFalse(score_mixed(json.dumps(data), records))
        self.assertFalse(score_mixed("42 60 10 255", cases[-1][1]))
        self.assertTrue(score_mixed("42 60 16 255", cases[-1][1]))

    def test_release_evidence(self):
        report = evaluate()
        main = report["timed"]["pairs"]["all/a-s"]
        self.assertEqual((main["pairs"], main["identical"]), (24, 24))
        self.assertEqual(main["before"]["correct"], main["after"]["correct"])
        self.assertGreater(report["timed"]["cutoffs"], 0)
        self.assertGreater(report["discovery"]["boundary_replacements"], 0)
        self.assertGreater(report["routes"]["head/3"]["calls"], 0)

    def test_counter_errors_and_corrupted_paths(self):
        for update in ("hits", "boundary", "duration", "missing", "marker"):
            rows = read("gate-discovery")
            row = next(r for r in rows if r["k"] == "r" and r["name"] == "code-1")
            t = row["trace"]
            if update == "hits":
                t["copy"][1] += 1
            elif update == "boundary":
                t["boundaries"].clear()
            elif update == "duration":
                t["windows"][0][-1] = float("nan")
            elif update == "missing":
                t["windows"].pop()
            else:
                row["reference_proposed"] += 1
            with self.assertRaises(ValueError):
                check_trace(row)
        row = next(r for r in read("gate-trace") if r.get("cutoffs"))
        row["cutoffs"] = 0
        with self.assertRaises(ValueError):
            check_trace(row)

    def test_seed_order_and_timing_isolation(self):
        for patch in (
            dict(trace={}),
            dict(gate="changed"),
            dict(greedy=False),
            dict(cutoffs=999),
        ):
            rows = read("gate-mixed")
            next(r for r in rows if r["k"] == "s" and r["name"] == "ring-1").update(
                patch
            )
            with self.assertRaises(ValueError):
                paired(rows, "mixed")
        with self.assertRaises(ValueError):
            paired(read("gate-mixed")[::-1], "mixed")
        rows = read("gate-sample")
        next(r for r in rows if r["k"] == "s")["sample_bypass"] = False
        with self.assertRaises(ValueError):
            sampled(rows)

    def test_expert_reuse_scopes(self):
        a, b = list(range(8)), list(range(4, 12))
        self.assertEqual(
            layer_counts([a, b, a, b], 3, 0, 100),
            (1, 32, 24, 12, 8, 3200, 2400, 1200, 800),
        )
        with self.assertRaises(ValueError):
            layer_counts([[0] * 8, b], 1, 1, 100)
        rows = read("gate-routes")
        rows[0]["trace"]["routes"]["head/3"][0] -= 1
        with self.assertRaises(ValueError):
            routing(read("gate-discovery"), rows)
