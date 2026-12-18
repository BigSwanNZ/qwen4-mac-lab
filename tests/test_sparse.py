"""Offline checks for sparse replay geometry, state evidence and request eligibility."""

from collections import Counter
import unittest

from compare import check_grouped, compare
from experiments import read
from sparse_kernels import layout, replace_one
from sparse_path import eligible
from sparse_replay import overlap
from sparse_report import ROOT, diagnostics, evaluate, trajectory


class Mask(list):
    def reshape(self, n):
        if n != -1:
            raise ValueError(n)
        return self

    def tolist(self):
        return list(self)


class SparseTests(unittest.TestCase):
    def test_partition_boundaries(self):
        def planner(groups, n):
            return None if groups != 8 else 128 if n < 16384 else 512

        self.assertTrue(eligible(4, 2052, 16, planner))
        self.assertTrue(eligible(8, 16384, 16, planner))
        for w, first, h in [
            (1, 2052, 16),
            (4, 2051, 16),
            (8, 16381, 16),
            (4, 16383, 16),
            (8, 3000, 24),
            (4, 4096, 8),
            (8, 131066, 16),
        ]:
            self.assertFalse(eligible(w, first, h, planner))
        self.assertEqual(layout(4093, 4), 1)
        self.assertEqual(layout(4097, 4), 2)
        self.assertEqual(layout(131065, 8), 32)
        for w, first in [(1, 2052), (4, 2048), (8, 131066)]:
            with self.assertRaises(ValueError):
                layout(first, w)

    def test_checked_source_rewrite(self):
        self.assertEqual(replace_one("abc", "b", "B"), "aBc")
        for source in ("aa", "bb"):
            with self.assertRaises(RuntimeError):
                replace_one(source, "b", "B")

    def test_deduplication_and_causal_tail(self):
        a = Mask([True] * 2048 + [False] * 8 + [True])
        b = Mask([False] * 8 + [True] * 2048 + [True] * 2)
        self.assertEqual(overlap([[a, b]]), [510, 514])
        for pos in (0, 2049, -1):
            wrong = Mask(a)
            wrong[pos] = not wrong[pos]
            with self.assertRaises(RuntimeError):
                overlap([[wrong, b]])

    def test_actual_telemetry(self):
        report = evaluate(ROOT)
        numbers = report["trace"]["totals"]
        self.assertEqual(numbers["captures"], 12)
        self.assertEqual(numbers["proofs"], 72)
        self.assertEqual(numbers["states"], 14976)
        self.assertEqual(numbers["sparse_arrays"], 12960)
        self.assertEqual(numbers["stress_rows"], 168)
        self.assertEqual(numbers["stages"], 504)
        self.assertEqual(numbers["forwards"], 588)
        self.assertEqual(report["trace"]["cases"]["context390"]["windows"][1], 1)
        for name, n in (("sparsepair", 16), ("complete", 6), ("quality", 30)):
            s = report["requests"][name]
            self.assertEqual(s["pairs"], n)
            self.assertEqual(s["identical"], n)
            self.assertFalse(s["new_errors"])

    def test_bad_replay_evidence(self):
        def probe():
            r = read("sparse")[2]
            trial = next(
                f["replay"] for w in r["trace"] for f in w["calls"] if "replay" in f
            )
            return r, trial

        for k in ("dependent", "ops", "proof"):
            row, r = probe()
            r[k].pop()
            with self.assertRaises(ValueError):
                trajectory(row, Counter())
        for field in ("ops", "dependent"):
            for i, bad in ((0, 44), (1, "unverified"), (2, 0)):
                row, r = probe()
                r[field][0][i] = bad
                with self.assertRaises(ValueError):
                    trajectory(row, Counter())
        for k, bad in (("overlap", [999999, 5120]), ("accepted", 0)):
            row, r = probe()
            r[k] = bad
            with self.assertRaises(ValueError):
                trajectory(row, Counter())

    def test_unexpected_activation_or_cache_position(self):
        for key, value in (
            ("offset", 123),
            ("width", 9),
            ("path", {"layers": 10}),
            ("tokens", []),
        ):
            r = read("sparse")[2]
            r["trace"][0]["calls"][0][key] = value
            with self.assertRaises(ValueError):
                trajectory(r, Counter())
        for k, v in (("copy", True), ("cycle", 1), ("end", 1), ("accepted", 7)):
            r = read("sparse")[2]
            r["trace"][0][k] = v
            with self.assertRaises(ValueError):
                trajectory(r, Counter())
        r = read("sparseedge")[0]
        r["trace"][0]["stress"].pop()
        with self.assertRaises(ValueError):
            trajectory(r, Counter())

    def test_unmatched_or_private(self):
        controls = read("sparsebase")
        for k, v in (
            ("comparable_sha256", "0" * 64),
            ("steps", [8192]),
            ("ok", False),
            ("cached", 10),
            ("msg", {}),
        ):
            rows = read("sparse")
            rows[1][k] = v
            with self.assertRaises(ValueError):
                diagnostics(controls, rows, read("sparseedge"))

    def test_false_kernel_activation(self):
        for grouped in (None, {"4": 0, "8": 0}, {"4": 1, "8": 0}, {"4": -10, "8": 0}):
            rows = read("sparsepair")
            v = next(r for r in rows if r["k"] == "V" and r["name"] == "pick88")
            v["grouped"] = grouped
            with self.assertRaises(ValueError):
                compare(rows, "a", "V")
        v = next(r for r in read("sparse-daily") if r["k"] == "V")
        v["grouped"] = {"4": 10, "8": 0}
        with self.assertRaises(ValueError):
            check_grouped(v)
