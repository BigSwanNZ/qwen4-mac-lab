"""Offline geometry, coverage, accounting and isolation checks."""

from collections import Counter
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark
from branch_report import BASE
import hc_path
import hc_rows
import joint_probe
import joint_report as report


class JointTests(unittest.TestCase):
    def test_summary(self):
        result = report.analyze(BASE)
        self.assertEqual(
            result["joint"]["totals"],
            dict(cycles=913, sites=14, states=54432, local=17724, timed=2520),
        )
        self.assertEqual(
            result["hcrows"]["totals"],
            dict(cycles=913, sites=14, states=63504, local=224840, timed=1680),
        )
        self.assertEqual(result["joint"]["arms"]["hc"]["saved_ms"], 3.8965)
        self.assertEqual(result["hcrows"]["arms"]["pair"]["faster"], 14)
        g = result["hcpair"]["greedy"]
        self.assertEqual((g["active"], g["bypass"], g["equal"]), (1696, 96, 12))
        self.assertEqual((g["rate_pct"], g["wall_saved_pct"]), (1.072, 0.799))
        self.assertEqual((g["a"]["ok"], g["w"]["ok"]), (8, 8))
        self.assertEqual(result["hcpair"]["sample"]["active"], 0)

    def test_schedule(self):
        for module in (joint_probe, hc_rows):
            for site in (0, 67, 173):
                seq = list(module.schedule(site))
                n = len(module.ARMS)
                self.assertEqual(len(seq), module.REPS * n)
                for i in range(0, len(seq), 2 * n):
                    self.assertEqual(set(seq[i : i + n]), set(module.ARMS))
                    self.assertEqual(
                        seq[i : i + n], list(reversed(seq[i + n : i + 2 * n]))
                    )

    def test_geometry(self):
        for m in (2, 4):
            width = 128 // m
            tile = width // 4
            self.assertLessEqual((width * m * 33) * 4 + 256 * m * 2, 32768)
            outputs = Counter()
            for z in range(4 // m):
                for y in range(8192 // width):
                    for t in range(128):
                        stream = t % 4
                        row = z * m + t // width
                        col = y * tile + (t % width) // 4
                        index = t // width * width + stream * tile + col - y * tile
                        self.assertTrue(0 <= index < 128)
                        self.assertEqual((index % width) // tile, stream)
                        self.assertEqual(index % tile, col - y * tile)
                        outputs[row, stream, col] += 1
            self.assertEqual(len(outputs), 4 * 4 * 2048)
            self.assertEqual(set(outputs.values()), {1})

    def test_ineligible(self):
        self.assertTrue(hc_path.allow(True, 3, False, 5))
        self.assertTrue(hc_path.allow(True, 3, False, 0))
        for spec in (
            (True, 3, False, 4),
            (True, 7, False, 6),
            (True, 3, True, 7),
            (False, 3, False, 0),
        ):
            self.assertFalse(hc_path.allow(*spec))
        with self.assertRaises(ValueError):
            hc_rows.project(None, None, 3, None, None, None, False)
        with self.assertRaisesRegex(RuntimeError, "Unsupported down"):
            hc_rows.split_down(None, None, 3, *([None] * 10))

    def test_invalid_benchmark(self):
        for job, variant in (
            ("hcpair", "W"),
            ("hcpair", "a"),
            ("hcpair", "Wa"),
            ("daily", "aW"),
            ("smoke", "W"),
        ):
            args = [
                "benchmark.py",
                "--suite",
                job,
                "--variants",
                variant,
                "--python",
                sys.executable,
                "--allow-model-code",
            ]
            errors = StringIO()
            with (
                patch.object(sys, "argv", args),
                redirect_stderr(errors),
                self.assertRaises(SystemExit),
            ):
                benchmark.benchmark()
            self.assertIn("Invalid variant list", errors.getvalue())

    def test_restores(self):
        class Attention:
            _fused_prologue = object()
            _fused_output = object()

        class Expert:
            _feed_forward = object()

        class Mixer:
            def __call__(self):
                pass

        class Head:
            def __call__(self):
                pass

        g = SimpleNamespace(_qwen4_verify=object(), qwen4_verify_step_fused=object())
        core = SimpleNamespace(
            _kernel_up_mix=object(),
            _kernel_norm_down=object(),
            _down_rps=object(),
            _up_outputs=object(),
        )
        q = SimpleNamespace(
            Qwen4ExpAttention=Attention,
            _Qwen4Verifier=Expert,
            Qwen4ExpGatedResidual=Mixer,
            hc_fused=core,
        )
        objs = (g, core, Attention, Expert, Mixer, Head)
        was = [dict(vars(o)) for o in objs]
        for tap in (
            joint_probe.Tap(None, {}, "hc", False),
            hc_rows.Trial(None, {}, "wide4", False),
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with tap.install(g, q, Head()):
                    raise RuntimeError("interrupted")
            self.assertEqual([dict(vars(o)) for o in objs], was)

    def test_reject_invalid_replays(self):
        for name, module in (("joint", joint_probe), ("hcrows", hc_rows)):
            rec = report.read(BASE, name)[0]["branch"]["joint"][0]
            for action in (
                lambda c: c["proof"].pop(),
                lambda c: c["proof"][1].__setitem__(0, 207),
                lambda c: c.update(text="unexpected"),
                lambda c: c["times"][1].__setitem__(2, False),
                lambda c: c["times"].pop(),
            ):
                value = deepcopy(rec)
                action(value)
                with self.assertRaises(ValueError):
                    report.proof(value, name == "hcrows")
                    report.timing(value, module)
        rec["prefixes"][2][0] = 0
        with self.assertRaises(ValueError):
            report.proof(rec, True)

    def test_reject_mismatched_responses(self):
        rows = report.read(BASE, "hcpair")
        for change in (
            lambda r: r[1].update(ok=True),
            lambda r: r[1].update(comparable_sha256="1" * 64),
            lambda r: r[1].update(rea=1),
            lambda r: r[1].update(text="private"),
            lambda r: r[1]["hc"].update(calls=0),
            lambda r: r[25]["hc"].update(active=1, calls=81, excluded=0),
            lambda r: r[2].update(cached=2),
            lambda r: r.pop(),
        ):
            values = deepcopy(rows)
            change(values)
            with self.assertRaises(ValueError):
                report.online(values)

    def test_cold_totals(self):
        result = report.cold(report.read(BASE, "coldmap"), report.read(BASE, "hcpair"))
        self.assertEqual(result["cold1316"]["split"]["fraction_pct"]["experts"], 31.853)
        self.assertEqual(result["buoys"]["chunk"]["chunks"], 3)

    def test_nested_accounting(self):
        source = report.read(BASE, "coldmap")
        paired = report.read(BASE, "hcpair")
        for edit in (
            lambda r: r[-1]["chunks"].pop(),
            lambda r: r[-1]["chunks"][1].update(rows=8192),
            lambda r: r[-1]["chunks"][0].update(kind="target"),
            lambda r: r[-1]["chunks"][-1]["ops"]["read"].__setitem__(0, 10),
            lambda r: r[-1]["chunks"][1]["ops"]["read"].__setitem__(1, 10**12),
            lambda r: r[-1]["chunks"][1]["ops"].update(raw=[1, 2]),
            lambda r: r[1].update(ok=False),
            lambda r: r[0].update(comparable_sha256="1" * 64),
            lambda r: r[2]["chunks"][1].update(host=1),
        ):
            rows = deepcopy(source)
            edit(rows)
            with self.assertRaises(ValueError):
                report.cold(rows, paired)
