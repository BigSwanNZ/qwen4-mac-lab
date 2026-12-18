"""Offline contract tests for the hardware experiments."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
from pathlib import Path

from test_lab import fixtures
from cases import followup, series
from compare import compare
from draft_head import supports, RANGES, VOCAB
import guarded_run
from reference_draft import Reference


class DraftSafety(unittest.TestCase):
    def test_rows_are_only_views_of_the_original_vocabulary(self):
        for spans in RANGES.values():
            edge = 0
            for start, end in spans:
                self.assertLessEqual(edge, start)
                self.assertLess(start, end)
                self.assertLessEqual(end, VOCAB)
                edge = end
        self.assertEqual(RANGES["full"], ((0, VOCAB),))

    def test_unknown_heads_and_non_greedy_fall_back(self):
        class Head(dict):
            bits = 8
            group_size = 64
            mode = "affine"
            weight = SimpleNamespace(shape=(VOCAB, 512))

        head = Head()
        mtp = type("Qwen4ExpMTPModule", (), {})()
        self.assertTrue(supports(head, mtp, 3, True, None))
        for args in [
            (head, mtp, 3, False, None),
            (head, mtp, 3, True, [1]),
            (head, mtp, 4, True, None),
            (head, None, 1, True, None),
            (None, mtp, 1, True, None),
        ]:
            self.assertFalse(supports(*args))
        head.bits = 4
        self.assertFalse(supports(head, mtp, 3, True, None))

    def test_reference_is_capped_and_read_only(self):
        ids = list(range(200))
        ref = Reference(ids)
        ids[30] = -1
        for n, room, wide, count in [
            (30, 44, True, 15),
            (30, 44, False, 7),
            (10, 44, True, 7),
            (30, 5, True, 5),
            (30, 1, True, 0),
            (198, 15, True, 0),
        ]:
            self.assertEqual(
                ref.propose(list(range(n)), room, wide), list(range(n, n + count))
            )
        self.assertEqual(ref.propose([0, 1, 2], 56, True), [])
        self.assertEqual(ref.propose([7] * 10, 56, True), [])

    def test_followups_use_different_queries_and_answers(self):
        for n in (390, 1200):
            jobs = [followup(n, i) for i in range(4)]
            self.assertEqual(len({task[1].rsplit("\n", 1)[0] for task, _ in jobs}), 1)
            self.assertEqual(
                len({answer for _, answers in jobs for answer in answers}), 12
            )
        self.assertEqual(len({task[1] for task in series()}), 12)

    def test_active_marker_required_on_shortlists(self):
        rows = fixtures()
        for r in rows:
            if r["k"] == "u":
                r.update(k="v", policy=None, draft_head="compact", draft_active=True)
        self.assertTrue(compare(rows, "a", "v")["parity"])
        rows[1]["draft_active"] = False
        with self.assertRaises(ValueError):
            compare(rows, "a", "v")

    def test_cache_cannot_leak_into_cold_suite(self):
        rows = fixtures()
        rows[0]["cached"] = 1
        with self.assertRaises(ValueError):
            compare(rows)
        follow = fixtures("followup")
        for r in follow:
            if r["k"] == "u":
                r.update(k="t", policy=None, cached=8)
        self.assertTrue(compare(follow, "a", "t")["parity"])
        follow[1]["cached"] = 10
        with self.assertRaises(ValueError):
            compare(follow, "a", "t")

    def test_busy_guard_never_executes(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch(
                "sys.argv",
                ["guarded_run.py", "--state-dir", td, "--", "--suite", "screen"],
            ),
            patch.object(guarded_run.sweep, "guard", return_value="memory") as check,
            patch.object(guarded_run.os, "execv") as launch,
            patch.object(guarded_run.os, "umask"),
        ):
            self.assertEqual(guarded_run.main(), 75)
            self.assertTrue(Path(td, "lock").exists())
            check.assert_called_once_with(extra_workers=2)
            launch.assert_not_called()


class LocalBatch(unittest.TestCase):
    def test_private_prompts_require_explicit_generation_choices(self):
        import benchmark
        import json

        row = {"prompt": "A", "thinking": True, "max_tokens": 256}
        self.assertTrue(benchmark.read_prompts([json.dumps(row)] * 2)[0]["thinking"])
        for v in [
            {**row, "thinking": 0},
            {**row, "max_tokens": True},
            {**row, "prompt": " "},
            {"prompt": "A"},
            dict(row, temperature=1.0),
        ]:
            with self.assertRaises(ValueError):
                benchmark.read_prompts([json.dumps(v)] * 2)

    def test_local_seed_is_not_in_the_prompt(self):
        import benchmark

        sample = {"prompt": "one", "thinking": True, "max_tokens": 32}
        calls = []

        def one(k, task, n, rep):
            calls.append((task[1], task[2], Path(k, "reference-mode").read_text()))
            return dict(msg={}, finish="stop", g=n, wall=1, t=n)

        import contextlib

        with (
            tempfile.TemporaryDirectory() as td,
            contextlib.chdir(td),
            patch.object(benchmark, "one", one),
            patch("builtins.print"),
        ):
            Path("y").mkdir()
            benchmark.local_batch("y", [sample, dict(sample, prompt="two")])
        self.assertEqual(
            calls, [("one", True, "seed-local"), ("two", True, "read-local")]
        )

    def test_code_checks_do_not_execute_output(self):
        from cases import code_contract

        code = "raise AssertionError()\nclass Stack:\n def __init__(self,cap=9): pass\n def top(self): pass\n"
        code += "".join(f"def test_{i}(): pass\n" for i in range(4))
        self.assertTrue(code_contract(code, ("Stack", 9, ("top",))))
        self.assertFalse(code_contract(code, ("Stack", 10, ("top",))))
        self.assertFalse(code_contract("invalid (", ("Stack", 9, ("top",))))


if __name__ == "__main__":
    unittest.main()
