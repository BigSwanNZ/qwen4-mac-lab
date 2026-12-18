"""Routed Q6 offsets, isolated proof controls, workload and task coverage."""

from collections import Counter
from contextlib import contextmanager, redirect_stderr
from contextvars import ContextVar
from copy import deepcopy
from io import StringIO
from random import Random
import sys
import tempfile
import unittest
from unittest.mock import patch

import benchmark
import guarded_run
import overlap_cases as cases
import overlap_probe as op
import read_probe as rp
import read_report as report
from rollback_report import BASE


class PackedChecks(unittest.TestCase):
    def test_every_word(self):
        rng = Random(714)
        for width in (2048, 512):
            for stride in (False, True):
                ranges = [rp.offsets(width, i, stride) for i in range(32)]
                for z, n in [(0, width * 3 // 8), (1, width // 64)]:
                    times = 8 if stride and z else 1
                    offsets = [idx for lane in ranges for idx in lane[z]]
                    self.assertEqual(
                        Counter(offsets), Counter(dict.fromkeys(range(n), times))
                    )
                    # Check aligned words including carry across the 16-bit half.
                    for halves in (
                        [65535] * n,
                        list(range(n)),
                        [rng.randrange(65536) for _ in range(n)],
                    ):
                        words = sum(
                            a + (b << 16)
                            for a, b in zip(halves[::2], halves[1::2], strict=True)
                        )
                        total = sum(halves[i] << ((i % 2) * 16) for i in offsets)
                        self.assertEqual(total % (2**32), words * times % (2**32))
        for w, i in [(1536, 0), (512, -1), (2048, 32)]:
            with self.assertRaises(ValueError):
                rp.offsets(w, i, True)

    def test_tile_assignment(self):
        for mode in op.PREFIXES:
            count, skip = op.ownership(mode)
            shared = [(i % 4, i // 4) for i in range(count - skip)]
            self.assertCountEqual(
                shared, [(r, b) for r in range(4) for b in range(129)]
            )
            if mode == "topk":
                self.assertEqual(skip, 4)
            if mode == "logits":
                self.assertCountEqual(
                    [(s % 4, s // 4) for s in range(skip * 2)],
                    [(r, e) for r in range(4) for e in range(256)],
                )
        with self.assertRaises(KeyError):
            op.ownership("native")
        for module in (rp, op):
            for site in (0, 67, 173):
                schedule = list(module.schedule(site))
                n = len(module.ARMS)
                self.assertEqual(len(schedule), n * module.REPS)
                for i in range(0, len(schedule), n * 2):
                    self.assertCountEqual(schedule[i : i + n], module.ARMS)
                    self.assertEqual(
                        schedule[i : i + n], schedule[i + n : i + 2 * n][::-1]
                    )

    def test_scope_ownership(self):
        live = ContextVar("live", default=None)
        record = []

        @contextmanager
        def scope(d):
            record.append(d)
            try:
                yield
            finally:
                record.pop()

        with rp.combined((scope, live)):
            self.assertEqual(live.get()[0]["calls"], 0)
            with self.assertRaises(RuntimeError):
                with rp.combined((scope, live)):
                    pass
            record[0].update(active=2, calls=162, down=162)
            live.get()[0].update(active=1, calls=3)
        with self.assertRaises(RuntimeError):
            with rp.combined((scope, live)):
                record[0]["calls"] = 81
        with self.assertRaises(ZeroDivisionError):
            with rp.combined((scope, live)):
                raise ZeroDivisionError
        self.assertIsNone(live.get())
        self.assertEqual(record, [])

    def test_guard_and_arms(self):
        for suite, n in [("routepair", 2), ("routecheck", 1), ("routecold", 1)]:
            with (
                tempfile.TemporaryDirectory() as td,
                patch.object(
                    sys,
                    "argv",
                    ["guarded_run.py", "--state-dir", td, "--", "--suite", suite],
                ),
                patch.object(
                    guarded_run.sweep, "guard", return_value="memory"
                ) as check,
                patch.object(guarded_run.os, "execv") as execute,
                patch.object(guarded_run.os, "umask"),
                redirect_stderr(StringIO()),
            ):
                self.assertEqual(guarded_run.main(), 75)
                check.assert_called_once_with(extra_workers=n)
                execute.assert_not_called()
        for suite, ks in [
            ("routepair", "a23"),
            ("routepair", "a243"),
            ("routecheck", "a4"),
            ("routecold", "a4"),
            ("routecheck", "a234"),
            ("combinedtrace", "0"),
            ("readcost", "1"),
            ("daily", "M"),
            ("held", "a2"),
            ("daily", "a4"),
            ("overlap", "M"),
        ]:
            err = StringIO()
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
                redirect_stderr(err),
                self.assertRaises(SystemExit),
            ):
                benchmark.benchmark()
            self.assertIn("Invalid variant list", err.getvalue())

    def test_order_and_seeds(self):
        orders = {}
        for task, n, answer, r, g, k in cases.plan():
            orders.setdefault((task[0], r), []).append(k)
            if not g:
                self.assertEqual(len(task) == 4, r < 4)
        for task, n, answer in cases.jobs():
            self.assertEqual(orders[task[0], 0], orders[task[0], 1][::-1])
        for values in orders.values():
            self.assertCountEqual(values, cases.ARMS)
        self.assertEqual(
            len({t[3]["seed"] for t, *_ in cases.plan() if len(t) == 4}), 8
        )
        self.assertEqual(len(list(cases.control_plan())), 117)


class Evidence(unittest.TestCase):
    def test_replays(self):
        rows = report.read(BASE, "combinedtrace")
        ref = report.reference(rows, tuple(report.branch_report.read(BASE))[0])
        self.assertEqual(
            ref["totals"],
            dict(cycles=922, copies=11, rejections=491, mixer=898, draft=893),
        )
        a = report.replay(report.read(BASE, "readcost"), rows, rp)
        self.assertEqual(
            a["totals"],
            dict(sites=14, states=87696, local=78400, timed=2240, receipts=1610219520),
        )
        self.assertEqual(a["paired_deltas_ms"]["joint_read_vs_tag"], 2.3657)
        self.assertEqual(a["paired_deltas_ms"]["joint_full_vs_read"], 0.3484)
        b = report.replay(report.read(BASE, "overlap"), rows, op)
        self.assertEqual(
            b["totals"],
            dict(sites=14, states=54432, local=66640, timed=1008, receipts=0),
        )
        self.assertEqual(b["arms"]["topk"]["saved_ms"], 0.0744)
        self.assertEqual(b["arms"]["logits"]["faster"], 3)

    def test_tamper(self):
        refs = report.read(BASE, "combinedtrace")
        old = report.read(BASE, "readcost")
        for modify in (
            lambda s: s["receipts"].pop(),
            lambda s: s["receipts"].__setitem__(1, True),
            lambda s: s["receipts"].__setitem__(0, 4096),
            lambda s: s["proof"].pop(),
            lambda s: s["prefixes"][-1].__setitem__(3, 198),
            lambda s: s.update(private="bad"),
            lambda s: s["times"].pop(),
            lambda s: s["times"][0].__setitem__(2, 0),
        ):
            rows = deepcopy(old)
            modify(rows[0]["branch"]["joint"][0])
            with self.assertRaises(ValueError):
                report.replay(rows, refs, rp)
        for change in (
            lambda r: r["branch"].update(trajectory_sha256="f" * 64),
            lambda r: r["bucket"].update(active=0),
            lambda r: r["hc"].update(down=0),
            lambda r: r.update(comparable_sha256="0" * 64),
            lambda r: r.update(rea=0),
        ):
            rows = deepcopy(old)
            change(rows[0])
            with self.assertRaises(ValueError):
                report.replay(rows, refs, rp)

    def test_live(self):
        live = report.live(report.read(BASE, "routepair"))
        self.assertEqual(
            live["greedy"]["joint_vs_dynamic"],
            dict(rate_pct=-0.071, saved_pct=0.037, wins=6),
        )
        self.assertEqual(live["greedy"]["2"]["rate_pct"], 10.332)
        self.assertEqual(live["greedy"]["4"]["active_shared"], 1894)
        self.assertEqual(live["extended"]["4"]["saved_pct"], 9.591)
        self.assertEqual(live["setup"]["a"]["inclusive_s"], 43.6386)
        for k in "234":
            self.assertEqual(live["seeded"][k]["equal"], 8)
            self.assertEqual(live["seeded"][k]["ok"], 3)
            self.assertNotIn("rate_pct", live["independent"][k])
        checks = report.live(report.read(BASE, "routecheck"), True)
        self.assertNotIn("ok", checks["complete"]["4"])
        self.assertEqual(checks["quality"]["4"]["equal"], 30)
        self.assertEqual(checks["cold"]["4"]["ok"], 3)

    def test_bad_live(self):
        for change in (
            lambda r: r[3]["shared"].update(calls=42),
            lambda r: r[0].update(finish="stop"),
            lambda r: r[2].update(rea=0),
            lambda r: r[4].update(think=False),
            lambda r: r[5].update(name="other"),
            lambda r: r[7].update(ok=False),
            lambda r: r[8].update(visible="extra"),
            lambda r: r[-1].update(cached=8),
            lambda r: r[-4].update(p=200),
            lambda r: r[53].update(comparable_sha256="c" * 64),
            lambda r: r.pop(),
        ):
            rows = report.read(BASE, "routepair")
            change(rows)
            with self.assertRaises(ValueError):
                report.live(rows)
        for change in (
            lambda r: r[3].update(ok=True),
            lambda r: r[95].update(ok=False),
            lambda r: r[-2].update(ok=False),
            lambda r: r[0].update(k="3"),
            lambda r: r.pop(),
        ):
            rows = report.read(BASE, "routecheck")
            change(rows)
            with self.assertRaises(ValueError):
                report.live(rows, True)

    def test_repeat(self):
        checks = report.read(BASE, "routecheck")
        cold = report.read(BASE, "routecold")
        result = report.cold_repeat(cold, checks)
        self.assertEqual(result["cold"]["4"]["equal"], 2)
        self.assertEqual(result["cold"]["4"]["ok"], 2)
        self.assertEqual([r["k"] for r in cold[3:6]], [r["k"] for r in cold[6:][::-1]])
        for row in cold[3:]:
            row["comparable_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            report.cold_repeat(cold, checks)
