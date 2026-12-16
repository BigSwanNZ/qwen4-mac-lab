"""Validate the public measurements, activation checks and negative controls."""

import unittest

from compare import compare
from experiments import evaluate, graph_summary, read, sample_summary, moe_summary
from reference_draft import remap


class EvidenceChecks(unittest.TestCase):
    def test_all_paired_outputs(self):
        report, moe = evaluate()
        for label, result in report.items():
            self.assertEqual(result["pairs"], result["identical"], label)
        self.assertEqual(report["engine/quality"]["after"]["correct"], 23)
        self.assertEqual(report["reference-check/all/a"]["after"]["correct"], 8)
        self.assertEqual(report["edit-check/all/a"]["after"]["correct"], 8)
        self.assertEqual(moe["equal_layer_outputs"], 8400)
        self.assertEqual(graph_summary(read("moe-proof")), dict(arrays=2600, hits=1000))

    def test_sampled_trials_are_separate(self):
        rows = read("runtime-sample")
        self.assertEqual(sample_summary(rows)["a"]["cases"], 15)
        with self.assertRaises(ValueError):
            compare(rows, "a", "e")
        with self.assertRaises(ValueError):
            sample_summary(rows[:-1])
        with self.assertRaises(ValueError):
            sample_summary(rows + rows[:1])

    def test_silent_fallback_is_detected(self):
        rows = read("moe-graph")
        next(r for r in rows if r["k"] == "g")["graph_active"] = False
        with self.assertRaises(ValueError):
            compare(rows, "a", "g")
        rows = read("moe-proof")
        rows[0]["probes"][0]["hits"] = 39
        with self.assertRaises(ValueError):
            graph_summary(rows)
        rows = read("moe-replay")
        rows[-1]["records"][-1]["measurements"].pop()
        with self.assertRaises(ValueError):
            moe_summary(rows)

    def test_no_stale_outputs_or_forged_reference_spans(self):
        for seed, patch in [
            (True, dict(reference_ready=True)),
            (True, dict(reference_used=True, ref_windows=1, reference_proposed=4)),
            (False, dict(reference_used=False)),
            (False, dict(reference_proposed=99_000)),
            (False, dict(ref_windows=-1)),
            (False, dict(changed_input_present=False)),
            (False, dict(finish="length")),
        ]:
            rows = read("reference-check")
            row = next(
                r for r in rows if r["k"] == "y" and r["name"].endswith("-0") == seed
            )
            row.update(patch)
            with self.assertRaises(ValueError):
                compare(rows, "a", "y")

    def test_edits_are_bounded_and_do_not_cascade(self):
        ids = [1, 2, 3, 2, 3, 4]
        self.assertEqual(remap(ids, [1, 2, 3, 4], [1, 9, 3, 4]), (1, 9, 3, 9, 3, 4))
        self.assertEqual(
            remap(ids, [1, 2, 8, 3, 4], [1, 3, 8, 9, 4]), (1, 3, 9, 3, 9, 4)
        )
        self.assertEqual(remap(ids, [1, 2, 3], [1, 3]), ())
        self.assertEqual(remap(ids, [2] * 2049, [2] * 2049), ())
        self.assertEqual(remap(ids, list(range(200)), list(range(300, 500))), ())
        self.assertEqual(ids, [1, 2, 3, 2, 3, 4])

    def test_edits_skip_changing_tables(self):
        rows = read("edit-series")
        tables = [r for r in rows if r["k"] == "n" and r["name"].startswith("records-")]
        self.assertEqual(
            [r["edit_mode"] for r in tables], ["off", "skip", "skip", "skip"]
        )
        self.assertFalse(any(r["reference_used"] for r in tables))
        tables[1].update(reference_used=True, ref_windows=1, reference_proposed=7)
        with self.assertRaises(ValueError):
            compare(rows, "a", "n")


if __name__ == "__main__":
    unittest.main()
