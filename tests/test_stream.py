"""Coverage, stable local routing, evidence and scope for tiled prefill."""

from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import sys
import unittest
from unittest.mock import patch

import benchmark
import stream_probe as probe
import stream_report as report
from rollback_report import BASE


class Tiles(unittest.TestCase):
    def test_exposure(self):
        order = list(probe.schedule(832))
        n = len(probe.MODES)
        self.assertEqual(len(order), probe.REPS * n)
        for i in range(0, len(order), 2 * n):
            self.assertCountEqual(order[i : i + n], range(n))
            self.assertEqual(order[i : i + n], order[i + n : i + 2 * n][::-1])

    def test_partition(self):
        for length in (4096, 3294, 2829):
            for span in probe.SPANS:
                parts = probe.tiles(length, span)
                self.assertTrue(
                    all(start < end <= start + span for start, end in parts)
                )
                for mult in (1, 8):
                    self.assertEqual(
                        [i for a, b in parts for i in range(mult * a, mult * b)],
                        list(range(length * mult)),
                    )
        for args in [(1, 4), (0, 512), (True, 512), (8, -512)]:
            with self.assertRaises(ValueError):
                probe.tiles(*args)

    def test_scope(self):
        for suite, ks in [
            ("gatecost", "7"),
            ("gatepair", "8"),
            ("daily", "9"),
            ("streamcost", "8"),
            ("daily", "8"),
            ("streamcost", "K"),
            ("streamcost", "a7"),
            ("bulk", "7"),
            ("daily", "7"),
        ]:
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "benchmark.py",
                        "--allow-model-code",
                        "--suite",
                        suite,
                        "--variants",
                        ks,
                        "--python",
                        sys.executable,
                    ],
                ),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as e,
            ):
                benchmark.benchmark()
            self.assertEqual(e.exception.code, 2)

    def test_private_gate_slice(self):
        from types import SimpleNamespace

        block = SimpleNamespace(size=4096)
        scores = [SimpleNamespace(shape=(1, 2048, 32)) for _ in range(2)]
        section = probe.Controls(block, scores)
        self.assertEqual(section.size, 4096)
        self.assertIs(
            section._project_gates(SimpleNamespace(shape=(1, 2048, 2048))), scores
        )
        with self.assertRaises(RuntimeError):
            section._project_gates(SimpleNamespace(shape=(1, 16, 2048)))
        self.assertFalse(hasattr(block, "scores"))

    def test_site(self):
        key = (0, 4096, 2, "experts")
        seed = 2002
        order = probe.schedule(seed)
        good = dict(
            stage="experts",
            layer=2,
            chunk=0,
            rows=4096,
            proof=[True] * 6,
            test=[[True] * 4 for _ in range(6)],
            times=[100 - i for i in order],
        )
        rows = report.site_measurement(good, key, 2)
        self.assertEqual([r["diff"] for r in rows], list(range(0, -7, -1)))
        for mutate in [
            lambda s: s.update(chunk=1),
            lambda s: s.update(rows=0),
            lambda s: s.update(layer=37),
            lambda s: s.update(unknown="text"),
            lambda s: s["times"].pop(),
            lambda s: s["test"][0].pop(),
            lambda s: s["proof"].__setitem__(1, False),
            lambda s: s["test"][0].__setitem__(1, 1),
        ]:
            bad = deepcopy(good)
            mutate(bad)
            with self.assertRaises(ValueError):
                report.site_measurement(bad, key, 2)
        good["test"][2][1] = False
        self.assertEqual(report.site_measurement(good, key, 2)[3]["bits"], "1011")


class Evidence(unittest.TestCase):
    def test_paired(self):
        rows = report.read(BASE, "gatepair")
        result = report.pairs(rows)
        self.assertEqual(result["median_wall_saved"], 0.884)
        self.assertEqual(result["saved"], dict(wall=2.471, ttft=2.625))
        self.assertEqual((result["comparisons"], result["active"]), (870, 580))
        for mutate in (
            lambda d: d[0]["steps"][0].__setitem__(2, 86),
            lambda d: d[2]["steps"][-1].__setitem__(1, 29),
            lambda d: d[3].update(mode="stock"),
            lambda d: d[-1].update(comparable_sha256="1" * 64),
            lambda d: d.pop(),
        ):
            modified = deepcopy(rows)
            mutate(modified)
            with self.assertRaises(ValueError):
                report.pairs(modified)

    def test_summary(self):
        report_data = report.analyze(BASE)
        counts = report_data["totals"]
        self.assertEqual(counts["sites"], 24)
        self.assertEqual(counts["timed"], 1344)
        self.assertEqual(counts["tests"], 792)
        self.assertEqual(counts["equal"], 528)
        s = report.analyze(BASE, gates=True)
        self.assertEqual(len(s["stages"]), 3)
        self.assertEqual(s["totals"]["sites"], 12)
        self.assertEqual(s["totals"]["controls"], 96)
        self.assertEqual(s["totals"]["tests"], 504)
        self.assertEqual(s["totals"]["equal"], 504)
        self.assertEqual(s["totals"]["timed"], 672)
        self.assertEqual(counts["controls"], 168)
        self.assertEqual(len(report_data["stages"]), 6)
        self.assertEqual(len(report_data["requests"]), 2)
