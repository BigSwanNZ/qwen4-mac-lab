"""Offline controls for exact state checks, live trajectories and barriers."""

from collections import Counter
from contextlib import redirect_stderr
from io import StringIO
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark
from experiments import read
from gdn_probe import schedule, strategy, position
from latency_probe import order, FIELDS
from rollback_report import (
    BASE,
    analyze,
    capture,
    head_budget,
    measure_gdn,
    summary,
    windows,
)


class RollbackTests(unittest.TestCase):
    def test_full_bundle(self):
        report = analyze(BASE)
        self.assertEqual(
            report["totals"],
            dict(
                cycles=263,
                partial=165,
                deferred=7890,
                resolved=4950,
                snapshots=12,
                timed=1584,
                checks=84,
                arrays=17472,
                requests=32,
                windows=2104,
                extra_forwards=8,
            ),
        )
        self.assertEqual(report["precomputed_proposals"]["all"]["pairs"], 16)
        self.assertEqual(report["gdn"]["context390"]["captured"], [3, 12, 23])

    def test_isolated_variants(self):
        for suite, variant in benchmark.DIAGNOSTICS.items():
            for job, keys in [
                (suite, "a"),
                (suite, variant + "a"),
                ("local", variant),
                ("daily", variant),
                ("smoke", variant + "a"),
            ]:
                with self.subTest(suite=job, ks=keys):
                    errors = StringIO()
                    args = [
                        "benchmark.py",
                        "--suite",
                        job,
                        "--variants",
                        keys,
                        "--python",
                        sys.executable,
                        "--allow-model-code",
                    ]
                    with (
                        patch.object(sys, "argv", args),
                        redirect_stderr(errors),
                        self.assertRaises(SystemExit) as raised,
                    ):
                        benchmark.benchmark()
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn("Invalid variant list", errors.getvalue())

    def test_orders(self):
        for cycle in (3, 11, 12, 23):
            for a in range(4):
                seq = [m for _, i, m in schedule(cycle) if i == a]
                k = 3 if a < 3 else 2
                orders = Counter(tuple(seq[i : i + k]) for i in range(0, len(seq), k))
                self.assertEqual(len(orders), 6 if a < 3 else 2)
                self.assertEqual(len(set(orders.values())), 1)
        self.assertEqual(len({order(i, 0)[0] for i in range(4)}), 4)
        for i in range(4):
            self.assertEqual(order(i, 0), order(i, 1)[::-1])

    def test_restore_on_error(self):
        g = SimpleNamespace(
            _qwen4_state_after=object(),
            qwen4_verify_step_fused=object(),
            _QWEN4_VERIFY_DEFERRED_STATES=True,
        )
        initial = vars(g).copy()
        for mode in ("stock", "eager", "ready"):
            with self.assertRaisesRegex(RuntimeError, "interrupt"):
                with strategy(g, mode, [1], True):
                    self.assertEqual(g._QWEN4_VERIFY_DEFERRED_STATES, mode != "eager")
                    raise RuntimeError("interrupt")
            self.assertEqual(vars(g), initial)

    def test_offset_pairs(self):
        values = [SimpleNamespace(offset=127, _index_offset=127) for _ in range(10)]
        self.assertEqual(position(values), 127)
        with self.assertRaises(RuntimeError):
            position(values[:-1])
        values[4]._index_offset = 130
        with self.assertRaises(RuntimeError):
            position(values)

    def test_incomplete_or_mispaired(self):
        for key, value in (
            ("resolved", 0),
            ("deferred", 29),
            ("accepted", 4),
            ("cycle", 4),
            ("width", 2),
            ("host_ns", 0),
        ):
            row = read("gdn")[0]
            row["records"][1][key] = value
            with self.assertRaises(ValueError):
                measure_gdn(row)
        for key in ("proofs", "timings"):
            sample = read("gdn")[0]["records"][3]["replay"]
            sample[key].pop()
            with self.assertRaises(ValueError):
                capture(3, sample)
        for i, value in ((0, 1), (1, 4), (2, "unknown"), (3, 0), (4, -1)):
            sample = read("gdn")[0]["records"][3]["replay"]
            sample["timings"][0][i] = value
            with self.assertRaises(ValueError):
                capture(3, sample)

    def test_failed_barrier_or_wrong_path(self):
        live = read("gdn")[0]["records"]
        for key, value in (
            ("entry", 0),
            ("backbone", 1),
            ("head", 0),
            ("materialize", 1),
            ("width", 7),
            ("accepted", 42),
            ("boundary", 1),
            ("gap", 1),
        ):
            row = read("latency")[1]
            row["windows"][0][FIELDS.index(key)] = value
            with self.assertRaises(ValueError):
                windows(row, live, "entry")
        row = read("latency")[3]
        row["windows"][0][FIELDS.index("dispatch")] = 0
        with self.assertRaises(ValueError):
            windows(row, live, "dispatch")

    def test_private_fields_missing_runs_and_changed_outputs(self):
        rows = read("gdn")
        for key, value in (
            ("msg", "unexpected"),
            ("comparable_sha256", "0" * 64),
            ("ttft", float("nan")),
            ("k", "a"),
            ("greedy", False),
            ("ok", False),
        ):
            timed = read("latency")
            timed[-1][key] = value
            with self.assertRaises(ValueError):
                summary(rows, timed)
        with self.assertRaises(ValueError):
            summary(rows, read("latency")[:-1])

    def test_precomputed_proposals_cannot_pass_as_ordinary(self):
        rows = read("gdn")
        for key, value in (
            ("matched", False),
            ("reused", 0),
            ("calls", 0),
            ("mode", "stock"),
            ("verified_rows", 0),
            ("case_sha256", "f" * 64),
        ):
            timed = read("ceiling")
            timed[2][key] = value
            with self.assertRaises(ValueError):
                head_budget(rows, timed)
        with self.assertRaises(ValueError):
            head_budget(rows, read("ceiling")[1:])
