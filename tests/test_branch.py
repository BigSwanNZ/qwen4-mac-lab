"""Offline negative controls for branch coverage, causal costs and MoE isolation."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
import unittest

from branch_cases import score, secondary_check
from branch_replay import prefix, order, summarize
from branch_report import BASE, analyze, read
from verifier_budget import ARMS, hooks, schedule


class BranchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = tuple(read(BASE))

    def test_results(self):
        result = analyze(*self.bundle)
        self.assertEqual(result["gains"], [815, 39, 14, 34])
        self.assertEqual(result["ties"], [44, 30, 23])
        self.assertEqual([sum(x) for x in result["histogram"]], [204, 140, 119])
        t = result["totals"]
        self.assertEqual(
            (t["reject"], t["excluded_rejects"], t["rejections"]), (463, 13, 476)
        )
        self.assertEqual((t["cycles"], t["forks"], t["proof_arrays"]), (913, 902, 5824))
        self.assertEqual((t["strict"], t["secondary"], t["extra"]), (6, 7, 169))
        self.assertEqual(result["fixed_start_median_rate_pct"]["free"], 1.094)
        self.assertEqual(result["budget"]["gate"]["saved_ms"], 2.5683)
        self.assertEqual(result["budget"]["ffn"]["saved_ms"], 4.466)

    def test_negative_controls(self):
        # One real request with thinking and multiple replay sites.
        for edit in (
            lambda a, t, r, b: a.update(think=False),
            lambda a, t, r, b: t["branch"].update(trajectory_sha256="0" * 64),
            lambda a, t, r, b: r.update(comparable_sha256="0" * 64),
            lambda a, t, r, b: r.update(greedy=False),
            lambda a, t, r, b: r.update(rea=1),
            lambda a, t, r, b: r.update(n=4),
            lambda a, t, r, b: r.update(ok=False),
            lambda a, t, r, b: r.update(finish="length"),
            lambda a, t, r, b: r.update(ttft=float("nan")),
            lambda a, t, r, b: r["branch"].update(unexpected="text"),
            lambda a, t, r, b: r["branch"]["counts"].update(excluded_rejects=0),
            lambda a, t, r, b: r["branch"]["hist"][0].pop(),
            lambda a, t, r, b: r["branch"]["ties"].__setitem__(0, 200),
            lambda a, t, r, b: r["branch"]["gains"].__setitem__(2, True),
            lambda a, t, r, b: r["branch"]["costs"][0].pop(),
            lambda a, t, r, b: r["branch"]["prices"][1]["differences"][0].__setitem__(
                1, 1
            ),
            lambda a, t, r, b: r["branch"]["prices"][0]["costs"].pop(),
            lambda a, t, r, b: r["branch"]["prices"][0].update(site=1),
            lambda a, t, r, b: b["branch"].update(queued=1),
            lambda a, t, r, b: b["branch"]["budget"][0]["proof"][3].__setitem__(1, 0),
            lambda a, t, r, b: b["branch"]["budget"][1]["times"][2].__setitem__(0, -1),
            lambda a, t, r, b: b["branch"]["budget"].pop(),
        ):
            rows = deepcopy(self.bundle)
            edit(*(x[5] for x in rows))
            with (
                self.subTest(line=edit.__code__.co_firstlineno),
                self.assertRaises(ValueError),
            ):
                analyze(*rows)
        with self.assertRaises(ValueError):
            analyze(*(x[:-1] for x in self.bundle))

    def test_prefix_censoring(self):
        self.assertEqual(prefix([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(prefix([1, 2, 3], [1, 2, 3, 4]), 3)
        # The alternative is independently valid for four tokens but the next
        # cache boundary permits only two. The final rejection is censored.
        windows = [
            (
                [0, False, [9, 8, 7], 0, [1]],
                dict(
                    kind="reject",
                    rank=2,
                    tied=True,
                    cost=[1, 2, 3],
                    verified=[1, 2, 3, 4],
                    distance=2,
                    shift=0,
                ),
            ),
            ([1, True, [7, 8, 9], 0, [2]], dict(kind="copy")),
            ([2, False, [3, 4, 5], 1, [3, 4]], dict(kind="forced")),
            ([4, False, [6, 7, 8], 0, [5]], dict(kind="reject", rank=2, tied=False)),
        ]
        data = summarize(windows)
        self.assertEqual(data["hist"][0][0], 1)
        self.assertEqual(data["counts"]["excluded_rejects"], 3)
        self.assertEqual(data["gains"], [0, 1, 0, 0])
        windows[0][1]["verified"][1] = 8
        with self.assertRaisesRegex(RuntimeError, "Different verified"):
            summarize(windows)

    def test_scoring(self):
        for text in ("**1320**", r"\boxed{1320}"):
            self.assertFalse(score("orbits", text, "1320"))
            self.assertTrue(secondary_check("orbits", text, "1320"))
        for text in ("1320}", "132", "**132**", "x1320"):
            self.assertFalse(secondary_check("orbits", text, "1320"))

    def test_orders(self):
        for seq, labels in [(list(order()), (4, 5, 7)), (list(schedule(67)), ARMS)]:
            width = len(labels)
            for col in range(width):
                counts = Counter(seq[col::width])
                self.assertEqual(set(counts), set(labels))
                self.assertEqual(len(set(counts.values())), 1)
            for i in range(0, len(seq), width):
                self.assertEqual(set(seq[i : i + width]), set(labels))

    def test_restore_on_error(self):
        class Parent:
            _feed_forward = object()

        class Verifier(Parent):
            pass

        model = SimpleNamespace(_Qwen4Verifier=Verifier)
        kernels = SimpleNamespace(routed_window=object(), _window_down=object())
        orig = vars(kernels).copy()
        for arm in ARMS:
            with self.assertRaisesRegex(RuntimeError, "interrupt"):
                with hooks(model, kernels, None, [], arm, False):
                    raise RuntimeError("interrupt")
            self.assertNotIn("_feed_forward", vars(Verifier))
            self.assertEqual(vars(kernels), orig)
