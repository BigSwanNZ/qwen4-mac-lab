"""Offline checks for detached stage timings and deeper draft experiments."""

from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
from itertools import product
import sys
import unittest
from unittest.mock import patch

import benchmark
import bulk_probe
import bulk_report as report
import depth_probe
from rollback_report import BASE


class BulkTests(unittest.TestCase):
    def test_summary(self):
        summary = report.analyze(BASE)
        layer = summary["bulk"]
        self.assertEqual(
            layer["totals"], dict(sites=24, control=216, tests=168, timed=2400)
        )
        self.assertEqual(
            layer["parity"],
            dict(
                direct={"11111": 12},
                merged={"1100": 12},
                dense={"1100": 12},
                indirect={"0": 12},
            ),
        )
        self.assertEqual(layer["stage"]["experts_4096"]["ms"]["gate"], 7.3234)
        depth = summary["depth"]
        self.assertEqual(
            depth["totals"],
            dict(
                cycles=913,
                queued=2657,
                sites=402,
                checks=99696,
                extra=556,
                timed=1608,
                ok=6,
            ),
        )
        self.assertEqual(depth["skips"], dict(boundary=16, copy=5))
        for label in ("first", "reverse"):
            self.assertEqual(summary[label]["run1"]["gains"], [186, 30, 32, 154])
        self.assertEqual(depth["aggregate"]["run1"]["feasible"], 0)

    def test_exposure(self):
        for kind, parts in bulk_probe.PARTS.items():
            order = list(bulk_probe.schedule(8200, kind))
            n = len(parts)
            self.assertEqual(len(order), n * bulk_probe.REPS)
            for j in range(0, len(order), 2 * n):
                self.assertCountEqual(order[j : j + n], parts)
                self.assertEqual(
                    order[j : j + n], list(reversed(order[j + n : j + 2 * n]))
                )

    def test_fragments(self):
        # Address bounds of the Metal kernel, in units of four channels.
        seen = bytearray(4096 * 32)
        rows = set()
        for tid in range(32768):
            row = tid // 8
            lane = tid % 8
            if lane == 0:
                rows.add(row)
            for j in range(4):
                seen[row * 32 + lane + j * 8] += 1
                self.assertLess((row // 256) * 32 + lane + j * 8, 512)
        self.assertEqual(rows, set(range(4096)))
        self.assertEqual(set(seen), {1})

    def test_unsafe_mode(self):
        for label, key in (
            ("bulk", "a"),
            ("bulk", "KE"),
            ("smoke", "K"),
            ("depthcost", "F"),
            ("depthflip", "E"),
            ("daily", "aE"),
            ("held", "F"),
        ):
            err = StringIO()
            argv = [
                "benchmark.py",
                "--suite",
                label,
                "--variants",
                key,
                "--python",
                sys.executable,
                "--allow-model-code",
            ]
            with (
                patch.object(sys, "argv", argv),
                redirect_stderr(err),
                self.assertRaises(SystemExit),
            ):
                benchmark.benchmark()
            self.assertIn("Invalid variant list", err.getvalue())

    def test_bad_layers(self):
        source = report.read(BASE, "bulk")
        prior = report.read(BASE, "coldmap")[:2]
        for edit in (
            lambda r: r[0].update(ok=False),
            lambda r: r[1].update(cached=4096),
            lambda r: r[1]["layers"].pop(),
            lambda r: r[0]["layers"][0].update(rows=8192),
            lambda r: r[0]["layers"][1].update(text="forbidden"),
            lambda r: r[0]["layers"][1]["layout"].__setitem__(1, 4),
            lambda r: r[0]["layers"][0]["proof"].__setitem__(0, False),
            lambda r: r[0]["layers"][0]["test"].__setitem__(2, 1),
            lambda r: r[0]["layers"][1]["times"].__setitem__(0, 0),
            lambda r: r[0]["layers"][0]["times"].pop(),
        ):
            rows = deepcopy(source)
            edit(rows)
            with self.assertRaises(ValueError):
                report.layers(rows, prior)

    def test_trigger(self):
        full = ([1, False, [2, 3, 4], 3, [2, 3, 4, 5]], {})
        copied = ([1, True, [2, 3, 4], 3, [2, 3, 4, 5]], {})
        partial = ([1, False, [2, 3, 4], 2, [2, 3, 6]], {})
        self.assertEqual(depth_probe.streak([]), 0)
        self.assertEqual(depth_probe.streak([full, copied, full, full]), 2)
        self.assertEqual(depth_probe.streak([full, partial]), 0)
        with self.assertRaises(RuntimeError):
            depth_probe.summarize(
                [(full[0], dict(out=[2, 3, 4, 5], long=[2, 3, 4, 5, 0])), full]
            )

    def test_bad_depth(self):
        first = report.read(BASE, "depthcost")
        second = report.read(BASE, "depthflip")
        base, trace = tuple(report.branch_report.read(BASE))[:2]
        for edit in (
            lambda r: r.pop(),
            lambda r: r[0].update(think=False),
            lambda r: r[0]["branch"].update(queued=1),
            lambda r: r[1]["branch"]["depth"].update(private=True),
            lambda r: r[2]["branch"]["depth"]["lengths"].pop(),
            lambda r: r[0]["branch"]["depth"]["trials"][1].update(site=1),
            lambda r: r[0]["branch"]["depth"]["trials"][0].update(extra=4),
            lambda r: r[0]["branch"]["depth"]["trials"][0].update(proof=123),
            lambda r: r[0]["branch"]["depth"]["trials"][0].update(first=3),
            lambda r: r[0]["branch"]["depth"]["trials"][0]["times"][1].pop(),
            lambda r: r[0]["branch"]["depth"]["trials"][0]["kept"].__setitem__(0, 0),
            lambda r: r[2]["branch"]["depth"]["skipped"].update(boundary=2),
        ):
            rows = deepcopy(second)
            edit(rows)
            with self.assertRaises(ValueError):
                report.depth(first, base, trace, flipped=rows)

    def test_bound(self):
        for trials in (
            [],
            [(0, 0)],
            [(2, 20_000_000), (3, 2_000_000), (0, -1_000_000), (1, 50_000_000)],
        ):
            best = 0
            for bits in product((0, 1), repeat=len(trials)):
                num = 15 + sum(f * g for f, (g, t) in zip(bits, trials, strict=True))
                den = 15 + sum(
                    f * t * 200 / 1e9 for f, (g, t) in zip(bits, trials, strict=True)
                )
                best = max(best, num / den - 1)
            got = report.budget(15, 200, trials)
            self.assertAlmostEqual(got["oracle_pct"], best * 100, delta=0.00051)
            self.assertEqual(got["margin_at_25"] >= 0, best >= 0.25)
