"""Offline negative controls for prefill scheduling and trace integrity."""

import json
import unittest

from cases import cold_document
from compare import compare
from prefill_report import (
    EVIDENCE,
    boundary_summary,
    compare_proof,
    summarize,
    trace_summary,
)


def load(name):
    return list(
        map(json.loads, (EVIDENCE / f"prefill-{name}.ndjson").read_text().splitlines())
    )


class PrefillTests(unittest.TestCase):
    def test_same_document_prefix(self):
        docs = []
        for size in (390, 1200, 2400):
            task, answer = cold_document(size)
            lines = task[1].splitlines()
            self.assertEqual([lines[i] for i in (23, size // 2 - 7, size - 13)], answer)
            docs.append(lines[: size + 1])
        self.assertTrue(all(a == b[: len(a)] for a, b in zip(docs, docs[1:])))

    def test_same_text_cannot_override_activation_mismatch(self):
        proof = compare(load("proof"), "a", "q")
        self.assertEqual(proof["mismatches"], [])
        self.assertEqual(proof["internal"], dict(equal=0, checked=44, rollbacks=20))
        self.assertFalse(proof["parity"])

    def test_cache_drift_rejected(self):
        for field, value in [("index", 12), ("layer", 1), ("rows", 5), ("digest", "")]:
            rows = load("proof")
            rows[0]["chunks"][0][field] = value
            with self.assertRaises(ValueError):
                compare_proof(rows)
        rows = load("proof")
        next(c for c in rows[1]["chunks"] if c["rollback"])["rollback"] = False
        with self.assertRaises(ValueError):
            compare_proof(rows)

    def test_missing_or_instrumented_steps_invalid(self):
        for change in [
            dict(steps=[]),
            dict(cached=12),
            dict(chunks=[]),
            dict(steps=[8192, 2403]),
        ]:
            rows = load("cold")
            self.assertEqual(rows[0]["k"], "a")
            rows[0].update(change)
            with self.assertRaises(ValueError):
                compare(rows, "a", "q")

    def test_selection_coverage(self):
        for field, value in [
            ("offset", 0),
            ("phase", "scores"),
            ("ms", float("nan")),
            ("rows", 512),
        ]:
            traces = load("trace")
            traces[-1]["chunks"][-1]["ops"][-1][field] = value
            with self.assertRaises(ValueError):
                trace_summary(traces, load("cold"))
        traces = load("trace")
        traces[0]["chunks"][1]["ops"][2]["tiles"].pop()
        with self.assertRaises(ValueError):
            trace_summary(traces, load("cold"))

    def test_no_missing_stages(self):
        records = load("repeat")
        records[0]["boundary"].pop()
        with self.assertRaises(ValueError):
            boundary_summary(records)

    def test_full_screen(self):
        res = summarize()
        self.assertEqual(res["tiles"]["64x64/equal"], 24)
        self.assertEqual(res["tiles"]["128x32/different"], 24)
        self.assertEqual(res["paired"]["pairs"], 6)
        self.assertEqual(res["repeats"]["a"], dict(equal=88, checked=88))
        self.assertEqual(res["repeats"]["q"], dict(equal=44, checked=44))
        self.assertEqual(res["boundary"]["experts0"], [[True, True], [True, True]])
        self.assertEqual(res["boundary"]["gdn1"], [[True, False], [True, False]])
        self.assertEqual(res["boundary"]["qsa0"], [[False, False], [False, False]])
        self.assertFalse(res["exact"])


if __name__ == "__main__":
    unittest.main()
