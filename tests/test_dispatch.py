"""Strict replay accounting, numerical geometry and worker isolation."""

from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark
import branch_report
import dispatch_probe
import dispatch_report as report
import down_rows
import mixer_rows
from rollback_report import BASE
import traffic


class DispatchTests(unittest.TestCase):
    def test_recomputed(self):
        results = report.analyze(BASE)
        for name, states, local, timed in (
            ("dispatch", 18144, 0, 784),
            ("downrows", 72576, 64400, 1008),
            ("mixer", 114912, 415954, 1232),
        ):
            self.assertEqual(
                results[name]["totals"],
                dict(cycles=913, sites=14, states=states, local=local, timed=timed),
            )
            self.assertEqual(results[name]["instrumented"]["ok"], 6)
        d = results["dispatch"]
        self.assertEqual(d["arms"]["hold"]["delta_ms"], 3.7398)
        self.assertEqual(d["arms"]["late"]["vs_mirror_ms"], 0.0151)
        s = d["storage"]
        self.assertEqual(
            s["totals"],
            dict(
                windows=902,
                unique=721442,
                adjacent=912287,
                transitions=890,
                common=350922,
            ),
        )
        self.assertEqual(s["read_GB_s"], 727.9677)
        self.assertEqual(s["four"]["MB"], 4519.7719)
        self.assertEqual(s["draft_slots"]["MB"], 1873.8405)
        self.assertEqual(results["downrows"]["arms"]["two"]["delta_ms"], 0.0871)
        self.assertEqual(results["mixer"]["arms"]["pairteams"]["delta_ms"], -0.392)
        self.assertEqual(results["mixpair"]["greedy"]["equal"], 12)
        live = results["mixpair"]["greedy"]
        self.assertEqual(
            (live["wins"], live["active"], live["bypass"]), (11, 1740, 102)
        )
        self.assertEqual((live["rate_pct"], live["wall_saved_pct"]), (2.614, 1.594))
        self.assertEqual(results["mixpair"]["extended"]["wall_saved_pct"], 2.7)
        self.assertEqual(results["mixpair"]["short"]["wall_saved_pct"], -8.89)
        sample = results["mixpair"]["sample"]
        self.assertEqual(
            (sample["active"], sample["a"]["ok"], sample["z"]["ok"]), (0, 8, 4)
        )
        paired = results["mixseeds"]["sample"]
        self.assertEqual(
            (paired["equal"], paired["a"]["ok"], paired["z"]["ok"], paired["active"]),
            (32, 30, 30, 0),
        )

    def test_matched_random_streams(self):
        rows = report.read(BASE, "mixseeds")
        hashes = {r["case_sha256"] for r in rows if not r["greedy"]}
        self.assertEqual(len(hashes), 32)
        for k in ("comparable_sha256", "case_sha256"):
            sample = deepcopy(rows)
            sample[3][k] = "1" * 64
            with self.assertRaises(ValueError):
                report.online(sample, mixer=True, seeded=True)

    def test_order(self):
        for module in (dispatch_probe, down_rows, mixer_rows):
            for site in (0, 67, 173):
                seq = list(module.schedule(site))
                n = len(module.ARMS)
                self.assertEqual(len(seq), n * module.REPS)
                for start in range(0, len(seq), 2 * n):
                    block = seq[start : start + n]
                    self.assertCountEqual(block, module.ARMS)
                    self.assertEqual(block, seq[start + n : start + 2 * n][::-1])
        self.assertEqual(
            dispatch_probe.boundary_ids("stock"), list(range(6)) + list(range(6, 40, 3))
        )
        self.assertEqual(dispatch_probe.boundary_ids("hold"), [])
        with self.assertRaises(ValueError):
            dispatch_probe.policy("missing")

    def test_restore(self):
        q = SimpleNamespace(
            _EAGER_DISPATCH=True,
            _EAGER_DISPATCH_WARMUP=6,
            _EAGER_DISPATCH_EVERY=3,
            _EAGER_DISPATCH_MAX_ROWS=64,
            Qwen4ExpDecoderLayer=object,
        )
        tap = dispatch_probe.Trial(None, {}, "hold", False)
        with self.assertRaisesRegex(RuntimeError, "interrupt"):
            with tap.install(None, q, None):
                self.assertFalse(q._EAGER_DISPATCH)
                raise RuntimeError("interrupt")
        self.assertTrue(q._EAGER_DISPATCH)

    def test_route_summary(self):
        self.assertEqual(traffic.size("expert.down"), [786432, 32768, 32768])
        choices = [list(range(8))] * 4
        layers = [
            (object(), SimpleNamespace(tolist=lambda: choices)) for _ in range(40)
        ]
        first, prev = traffic.route_counts(layers, {})
        self.assertEqual(first, [640, 0, 40] + [0] * 24)
        current, _ = traffic.route_counts(layers, prev)
        self.assertEqual(current[1], 320)
        choices[:] = [list(range(8 * i, 8 * i + 8)) for i in range(4)]
        self.assertEqual(
            traffic.route_counts(layers, prev)[0], [1280, 320] + [0] * 24 + [40]
        )
        choices[0] = [5] * 8
        with self.assertRaises(RuntimeError):
            traffic.route_counts(layers, prev)

    def test_ownership(self):
        # Map every input position to its residual strip and every non-padding
        # partial to exactly one writer in a Q8 mixer tile.
        for m, teams, rps in set(mixer_rows.TILES.values()):
            self.assertEqual(m % teams, 0)
            tiles = 256 // (8 * teams * rps)
            self.assertGreaterEqual(tiles, 8)
            writes = bytearray(4 * 2048)
            cols = bytearray(4 * 260)
            for first in range(0, 4, m):
                for block in range(tiles + 1):
                    if block < 8:
                        for t in range(teams * 256):
                            for b in range(m // teams):
                                row = first + b * teams + t // 256
                                writes[row * 2048 + t % 256 + block * 256] += 1
                    for warp in range(8 * teams):
                        for row in range(first, first + m):
                            if block == tiles:
                                if warp < 4:
                                    cols[row * 260 + 256 + warp] += 1
                            else:
                                for j in range(rps):
                                    cols[
                                        row * 260 + (block * 8 * teams + warp) * rps + j
                                    ] += 1
            self.assertEqual(set(writes), {1})
            self.assertEqual(set(cols), {1})

    def test_down_offsets(self):
        # The 36 outputs per four-row mixture include one shared expert per row.
        for n in (2, 4):
            for i in range(n * 8):
                pos = i + i // 8
                self.assertEqual(pos * 512 + pos // 9, (i // 8) * 4609 + (i % 8) * 512)
                self.assertLess(pos % 9, 8)
            self.assertEqual(
                {i + i // 8 for i in range(n * 8)} | {r * 9 + 8 for r in range(n)},
                set(range(n * 9)),
            )

    def test_invalid_traffic(self):
        data = report.read(BASE, "dispatch")[0]["branch"]["dispatch"]
        for change in (
            lambda x: x["geometry"][0]["expert.down"].__setitem__(2, 0),
            lambda x: x["geometry"][1]["vocabulary"].__setitem__(0, True),
            lambda x: x["routes"].__setitem__(0, None),
            lambda x: x["routes"][0].__setitem__(1, 1),
            lambda x: x["routes"][0].__setitem__(0, 639),
            lambda x: x["routes"][0].__setitem__(2, 41),
            lambda x: x["read"].__setitem__(0, 0),
            lambda x: x.update(tokens=[]),
        ):
            d = deepcopy(data)
            change(d)
            with self.assertRaises(ValueError):
                report.routes(d, len(data["routes"]), 0)

    def test_reject_interventions(self):
        for name, module in (
            ("dispatch", dispatch_probe),
            ("downrows", down_rows),
            ("mixer", mixer_rows),
        ):
            row = report.read(BASE, name)[0]["branch"]
            c = (
                row["dispatch"]["sites"][0]
                if module is dispatch_probe
                else row["joint"][0]
            )
            mutations = [
                lambda x: x.update(text="invalid"),
                lambda x: x["times"].pop(),
                lambda x: x["proof"][0].__setitem__(1, 7),
                lambda x: x["times"][0].__setitem__(1, False),
            ]
            if module is dispatch_probe:
                mutations.extend(
                    [
                        lambda x: x["calls"][1].__setitem__(0, 1),
                        lambda x: x["calls"][0].__setitem__(2, 1),
                        lambda x: x["times"][0].__setitem__(4, x["times"][0][0] + 1),
                    ]
                )
            else:
                mutations.extend(
                    [
                        lambda x: x["prefixes"].pop(),
                        lambda x: x["proof"][1].__setitem__(2, 199),
                    ]
                )
            for mutate in mutations:
                x = deepcopy(c)
                mutate(x)
                with self.assertRaises(ValueError):
                    report.proof(x, module)
                    report.timed(x, module)

    def test_reject_changed_task(self):
        base, trace, *_ = branch_report.read(BASE)
        for change in (
            lambda x: x["branch"].update(queued=0),
            lambda x: x.update(name="changed"),
            lambda x: x["branch"]["joint"].pop(),
            lambda x: x.update(output="sample"),
        ):
            rows = report.read(BASE, "downrows")
            change(rows[0])
            with self.assertRaises(ValueError):
                report.replay(rows, base, trace, down_rows)

    def test_online_controls(self):
        for change in (
            lambda rows: rows[1]["hc"].update(down=0),
            lambda rows: rows[25]["hc"].update(down=0),
            lambda rows: rows[1].update(comparable_sha256="a" * 64),
            lambda rows: rows[0].update(text="invalid"),
            lambda rows: rows[1].update(g=3),
            lambda rows: rows.pop(),
        ):
            rows = report.read(BASE, "mixpair")
            change(rows)
            with self.assertRaises(ValueError):
                report.online(rows, mixer=True)

    def test_restricted(self):
        for suite, variants in (
            ("dispatch", "C"),
            ("downrows", "aC"),
            ("mixer", "AI"),
            ("daily", "aI"),
            ("mixpair", "aW"),
            ("mixseeds", "Za"),
            ("mixpair", "Z"),
            ("hcpair", "aZ"),
            ("daily", "aZ"),
            ("sample", "A"),
        ):
            argv = [
                "benchmark.py",
                "--suite",
                suite,
                "--variants",
                variants,
                "--python",
                sys.executable,
                "--allow-model-code",
            ]
            err = StringIO()
            with (
                patch.object(sys, "argv", argv),
                redirect_stderr(err),
                self.assertRaises(SystemExit),
            ):
                benchmark.benchmark()
            self.assertIn("Invalid variant list", err.getvalue())
