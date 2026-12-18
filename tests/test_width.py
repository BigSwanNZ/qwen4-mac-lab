"""Detached width pricing, local counterfactuals and evidence integrity."""

from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import sys
import unittest
from unittest.mock import patch

import benchmark
import width_probe as probe
import width_report as report
from rollback_report import BASE


def synthetic(m, score=(50, 100)):
    table = [
        [10**6, 10**6, 10**6, 10**6 * (a + 1), 100 if a > 3 else 0] for a in probe.ARMS
    ]
    return m, score, table, deepcopy(table)


class Pricing(unittest.TestCase):
    def test_arms(self):
        self.assertEqual([probe.depth(a) for a in probe.ARMS], [0, 1, 2, 3, 1, 2, 3])
        self.assertEqual(
            [probe.wait_count(a) for a in probe.ARMS], [0, 0, 0, 0, 1, 2, 2]
        )
        for bad in (-1, 7, True, 0.0):
            with self.assertRaises(ValueError):
                probe.depth(bad)
        for i in range(8):
            order = probe.schedule(i, False)
            self.assertCountEqual(order, range(7))
            self.assertEqual(order[::-1], probe.schedule(i, True))

    def test_barriers_and_fit(self):
        self.assertEqual(report.decide([9, 45], None), 3)
        self.assertEqual(report.decide([10, 45], (9, 44)), 4)
        self.assertEqual(report.decide([9, 45], (9, 44)), 5)
        self.assertEqual(report.decide([9, 44], (9, 44)), 6)
        s = synthetic(1)
        task = ({"t": 100}, [s])
        self.assertIsNone(report.fit([task]))
        for x in s[2:]:
            x[4][3] = 10**6
        self.assertEqual(report.decide(s[1], report.fit([task])), 4)
        # A barrier is nested in submission, never charged twice.
        self.assertEqual(report.cost(s[2], 4), 4000000)

    def test_counterfactual(self):
        for accepted in range(4):
            s = synthetic(accepted)
            self.assertEqual(report.oracle(s, 200), accepted)
            self.assertEqual(report.oracle(s, 2000), 0)
            self.assertEqual(report.oracle(s, 2000, keep=True), accepted)
        s = synthetic(2)
        s[3][0][-2] += 2000000
        self.assertAlmostEqual(report.delta(s, 0, 200, 0), 0.007)
        self.assertAlmostEqual(report.delta(s, 0, 200, 1), 0.009)
        self.assertAlmostEqual(report.delta(s, 0, 200), 0.008)
        t = dict(t=200, branch=dict(queued=8), wall=0.1, name="example")
        out = report.estimate([(t, [s])], lambda *_: 0)
        self.assertEqual(out["lost"], 2)
        self.assertEqual(out["wall_saved_pct"], -8.0)
        self.assertEqual(out["median_pct"], -16.667)

    def test_separate_prices(self):
        x = synthetic(0)
        y = synthetic(3)
        x[2][1][0] += 10**8
        tasks = [(dict(name="one", t=200), [x, y, synthetic(0)])]
        a, b, c = report.robust(tasks)[0][1]
        self.assertEqual(report.delta(a, 1, 200), report.delta(c, 1, 200))
        self.assertAlmostEqual(report.delta(a, 1, 200), -0.002)
        self.assertAlmostEqual(report.delta(b, 1, 200), 0.008)
        self.assertEqual(report.fit(tasks), None)
        self.assertIsNotNone(report.fit(tasks, force=True))

    def test_required(self):
        a = dict(name="long", t=100, wall=1)
        o = dict(g=100, t=100, hc=dict(active=50), wall=1)
        out = report.required([(a, o)], ["long"])
        self.assertEqual(out["decode_ms"], 4)
        self.assertEqual(out["long_ms"], 3)
        o["hc"]["active"] = 0
        with self.assertRaises(ValueError):
            report.required([(a, o)], ["long"])

    def test_guard(self):
        for suite, ks in [
            ("widthcost", "6"),
            ("widthflip", "5"),
            ("smoke", "5"),
            ("combinedtrace", "6"),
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

    def test_terminal(self):
        state = type(
            "State", (), dict(boundary_emit_pending=False, copy_drafts=False, drafts=[])
        )()
        data = dict(site=1, accepted=1, out=[1, 2])
        self.assertEqual(
            probe.finish(dict(data), None, state, [1, 2], 1), dict(site=1, accepted=1)
        )
        with self.assertRaises(RuntimeError):
            probe.finish(dict(data), None, state, [1, 3], 1)
        state.copy_drafts = True
        self.assertEqual(
            probe.finish(dict(data), None, state, [1, 3], 1), {"skip": "transition"}
        )


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [
            report.read(BASE, s)[0] for s in ("combinedtrace", "widthcost", "widthflip")
        ]

    def test_amended(self):
        ref, forward, reverse = self.rows
        for key, val in [
            ("cycles", False),
            ("comparable_sha256", "a" * 64),
            ("ok", False),
        ]:
            with self.assertRaises(ValueError):
                report.match(ref, dict(forward, **{key: val}), reverse)
        for mutate in [
            lambda w: w.update(unknown=1),
            lambda w: w["skips"].update(copy=1),
            lambda w: w["sites"].pop(),
            lambda w: w["sites"].reverse(),
            lambda w: w["sites"][0]["checks"].update(commit=311),
            lambda w: w["sites"][0].update(confidence=[100, 100]),
            lambda w: w["sites"][0]["order"].reverse(),
            lambda w: w["sites"][0]["times"][0].__setitem__(4, 10**12),
            lambda w: w["sites"][1].update(history=1),
            lambda w: w["sites"][1].update(accepted=True),
        ]:
            tamper = deepcopy(forward)
            mutate(tamper["branch"]["width"])
            with self.assertRaises(ValueError):
                report.match(ref, tamper, reverse)

    def test_published(self):
        d = report.analyze(BASE)
        self.assertEqual(d["sites"] + sum(d["skips"].values()), 922)
        self.assertEqual(d["sites"], 854)
        self.assertEqual(
            [r["count"] for r in d["by_accepted"].values()], [205, 137, 115, 397]
        )
        self.assertEqual(d["required"]["bucketlive"]["decode_ms"], 1.7192)
        self.assertEqual(d["required"]["routepair"]["decode_ms"], 1.7727)
        self.assertEqual(d["fixed"][3]["median_pct"], 0)
        self.assertEqual(d["same_progress"]["lost"], 0)
        self.assertEqual(d["exact_width"]["lost"], 0)
        self.assertEqual(sum(v["count"] for v in d["by_accepted"].values()), d["sites"])
        for r in d["diagnostics"]:
            self.assertEqual((r["ok"], r["tokens"], r["reasoning"]), (6, 2665, 742))
