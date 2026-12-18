"""Paired control coverage, shortlist ownership, isolation and attribution."""

from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
from random import Random
import sys
import tempfile
import unittest
from unittest.mock import patch

import benchmark
import band_probe
import branch_report
import bucket_cases
import bucket_head
import guarded_run
import launch_probe as lp
import launch_report as report
from rollback_report import BASE


class LaunchTests(unittest.TestCase):
    def test_summary(self):
        result = report.analyze(BASE)
        replay = result["launch"]
        self.assertEqual(
            replay["totals"],
            dict(
                cycles=913,
                sites=14,
                timed=3528,
                states=127008,
                local=212310,
                device_markers=197568,
                edge_markers=65856,
            ),
        )
        self.assertEqual(replay["gaps"]["all"], [1.3924, 0.7986, 1.097])
        self.assertEqual(replay["arms"]["all_extra"]["wins"], 0)
        self.assertEqual(
            result["bands"]["policies"]["8x2"],
            dict(starts=877, complete=842, accepted=1623, lost=25),
        )
        self.assertEqual(
            result["bucketproof"]["totals"],
            dict(active=884, skips=29, calls=2652, matches=2617),
        )
        self.assertEqual(result["bucketlive"]["greedy"]["O"]["equal"], 12)
        self.assertEqual(result["bucketlive"]["sample"]["X"]["equal"], 12)
        self.assertEqual(result["bucketlive"]["greedy"]["O"]["rate_pct"], 10.807)
        self.assertEqual(result["bucketlive"]["extended"]["O"]["saved_pct"], 8.502)
        self.assertEqual(
            result["bucketlive"]["extended"]["remaining"],
            dict(
                median_pair_gap_ms=1.754,
                total_gap_s=2.4156,
                total_gap_ms_per_window=1.1246,
            ),
        )
        self.assertEqual(result["bucketcheck"]["complete"]["O"]["saved_pct"], 10.154)

    def test_known_controls(self):
        data = report.controls(report.read(BASE, "bucketcheck"))
        for label, n in [("quality", 30), ("complete", 6), ("cold", 3)]:
            self.assertEqual(data[label]["O"]["equal"], n)
            self.assertGreater(data[label]["O"]["active_draft"], 0)
        self.assertNotIn("ok", data["complete"]["O"])
        self.assertEqual(data["cold"]["O"]["ok"], 3)
        for change in (
            lambda r: r[-1].update(ok=False),
            lambda r: r[-1].update(cached=2),
            lambda r: r[2].update(comparable_sha256="b" * 64),
            lambda r: r[0].update(finish="length"),
            lambda r: r[60].update(ok=True),
            lambda r: r[1]["bucket"].update(calls=0),
            lambda r: r.pop(),
        ):
            rows = report.read(BASE, "bucketcheck")
            change(rows)
            with self.assertRaises(ValueError):
                report.controls(rows)

    def test_order(self):
        for site in (0, 67, 173):
            labels = list(lp.schedule(site))
            n = len(lp.ARMS)
            self.assertEqual(len(labels), n * lp.REPS)
            for j in range(0, len(labels), n * 2):
                self.assertCountEqual(labels[j : j + n], lp.ARMS)
                self.assertEqual(labels[j : j + n], labels[j + n : j + 2 * n][::-1])
        for i in range(6):
            self.assertCountEqual(bucket_cases.order(i, 0), "aZXO")
            self.assertEqual(bucket_cases.order(i, 0), bucket_cases.order(i, 1)[::-1])
        seeds = {
            task[3]["seed"]
            for task, _, _, _, greedy, _ in bucket_cases.plan()
            if not greedy
        }
        self.assertEqual(len(seeds), 12)

    def test_copy_bounds(self):
        self.assertEqual(lp.words([16, 128]), (4, 32))
        for bad in ([], [0, 4], [-4], [6]):
            with self.assertRaises(ValueError):
                lp.words(bad)
        self.assertEqual(sum(lp.COUNTS.values()), 225)
        names, out, src = lp.source(3, (32768, 32768, 4160), True, "down")
        self.assertEqual((len(names), len(out)), (7, 4))
        self.assertIn("t%260<256", src)
        names, out, src = lp.source(2, (4096, 8), True, "up")
        self.assertNotIn("src1)[t]", src)
        self.assertEqual(lp.source(2, (4096, 8), False, "")[1], ["receipt"])

    def test_buckets(self):
        from bucket_head import WIDTH, KEPT, STRIDE, VOCAB

        self.assertTrue(all(VOCAB % w == 0 for w in band_probe.WIDTHS))
        self.assertEqual(VOCAB, STRIDE * WIDTH)
        self.assertEqual((WIDTH, KEPT), (8, 2))
        writes = bytearray(VOCAB)
        for j in range(STRIDE):
            winners = bucket_head.selector([-(i + j) % 9 for i in range(WIDTH)])
            for i in winners:
                writes[j + STRIDE * i] += 1
            for lane in range(WIDTH):
                if lane not in winners:
                    writes[lane * STRIDE + j] += 1
        self.assertEqual(set(writes), {1})

    def test_winner_ties(self):
        rng = Random(32)
        for scores in [[-float("inf")] * 8, [0.0] * 8, [0, 0, 1, 1, 2, 2, 3, 3]] + [
            [rng.randrange(-8, 1) for _ in range(8)] for _ in range(512)
        ]:
            a = b = -float("inf")
            left, right = 0, 1
            for i, s in enumerate(scores):
                if i == 0 or s > a:
                    b, right = a, left
                    a, left = s, i
                elif i == 1 or s > b:
                    b, right = s, i
            self.assertEqual(bucket_head.selector(scores), [left, right])
        self.assertEqual(band_probe.first_miss([True, False, True]), 1)
        self.assertEqual(band_probe.first_miss([True] * 3), 3)
        with self.assertRaises(ValueError):
            bucket_head.selector([0] * 7)

    def test_bad_marker_or_site(self):
        c = report.read(BASE, "launch")[0]["branch"]["joint"][0]
        for change in (
            lambda x: x.update(debug="extra"),
            lambda x: x["receipts"].pop(),
            lambda x: x["receipts"].__setitem__(0, False),
            lambda x: x["receipts"].__setitem__(3, 80),
            lambda x: x["bytes"].update(down=0),
            lambda x: x["proof"][1].__setitem__(2, 29),
            lambda x: x["proof"].pop(),
            lambda x: x["times"].pop(),
            lambda x: x["times"][0].__setitem__(0, 0),
        ):
            value = deepcopy(c)
            change(value)
            with self.assertRaises(ValueError):
                report.counters(value)
                report.site_summary(value)

    def test_bad_matrix(self):
        base, trace, *_ = branch_report.read(BASE)
        for change in (
            lambda x: x.update(ids=[0]),
            lambda x: x["hist"][0][0].__setitem__(1, 12),
            lambda x: x["hist"].pop(),
            lambda x: x["skips"].update(prior=0),
            lambda x: x["skips"].update(copy=1),
            lambda x: x["hist"][1][0].__setitem__(0, False),
        ):
            rows = report.read(BASE, "bands")
            change(rows[0]["branch"]["bands"])
            with self.assertRaises(ValueError):
                report.coverage(rows, base, trace)
        rows = report.read(BASE, "bucketproof")
        rows[0]["branch"]["bucket"]["matches"] = 100000
        with self.assertRaises(ValueError):
            report.shadow(rows, base, trace)

    def test_bad_screen(self):
        for change in (
            lambda r: r[0].update(rea=1),
            lambda r: r[1].update(cached=1),
            lambda r: r[2]["bucket"].update(skips=0, active=0, calls=0),
            lambda r: r[3]["hc"].update(down=1),
            lambda r: r[-1].update(comparable_sha256="b" * 64),
            lambda r: r[3].update(content="private"),
            lambda r: r.pop(),
        ):
            rows = report.read(BASE, "bucketlive")
            change(rows)
            with self.assertRaises(ValueError):
                report.live(rows)
        with self.assertRaises(ValueError):
            report.bucket(dict(skips=0, active=1, calls=3), 1, False, False)

    def test_default_four_worker_guard(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(
                sys,
                "argv",
                ["guarded_run.py", "--state-dir", td, "--", "--suite", "bucketlive"],
            ),
            patch.object(guarded_run.sweep, "guard", return_value="memory") as check,
            patch.object(guarded_run.os, "execv") as execute,
            patch.object(guarded_run.os, "umask"),
            redirect_stderr(StringIO()),
        ):
            self.assertEqual(guarded_run.main(), 75)
            check.assert_called_once_with(extra_workers=2)
            execute.assert_not_called()

    def test_restricted_arms(self):
        for suite, ks in (
            ("daily", "X"),
            ("mixpair", "aZXO"),
            ("bands", "G"),
            ("launch", "Q"),
            ("bucketproof", "N"),
            ("bucketcheck", "aX"),
            ("bucketlive", "aZ"),
            ("bucketlive", "aZOX"),
            ("daily", "aO"),
            ("held", "aG"),
        ):
            argv = [
                "benchmark.py",
                "--suite",
                suite,
                "--variants",
                ks,
                "--python",
                sys.executable,
                "--allow-model-code",
            ]
            error = StringIO()
            with (
                patch.object(sys, "argv", argv),
                redirect_stderr(error),
                self.assertRaises(SystemExit),
            ):
                benchmark.benchmark()
            self.assertIn("Invalid variant list", error.getvalue())
