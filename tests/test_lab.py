import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import benchmark
import cases
import compare
import sweep
from schedule_qwen4 import DraftChoice, POLICIES


def fixtures(suite="held", policy="balanced"):
    rows = []
    for (name, rep), (digest, thinking, limit) in compare.design(suite).items():
        for key in "au":
            fixed = suite in ("held", "context", "smoke", "recheck")
            rows.append(
                dict(
                    k=key,
                    suite=suite,
                    name=name,
                    rep=rep,
                    case_sha256=digest,
                    think=thinking,
                    n=limit,
                    greedy=True,
                    cached=0,
                    checkpoint_index=benchmark.INDEX,
                    policy=policy if key == "u" else None,
                    t=100 if key == "a" else 105,
                    g=limit if fixed else 20,
                    ttft=0.1,
                    p=10,
                    wall=2 if key == "a" else 1.95,
                    comparable_sha256="a" * 64,
                    finish="length" if fixed else "stop",
                    cycles=40,
                    ok=True,
                )
            )
    return rows


class Controller(unittest.TestCase):
    def test_initial_depth_and_bounds(self):
        for name, spec in POLICIES.items():
            controller = DraftChoice(name)
            self.assertEqual(
                controller.choose(SimpleNamespace(depth_drafted=[])), spec[2]
            )
            for i in range(1, 50):
                stats = SimpleNamespace(
                    depth_drafted=[i] * 3, depth_accepted=[i, i // 2, 0]
                )
                self.assertIn(controller.choose(stats), (1, 2, 3))

    def test_responds_to_hits(self):
        for accepted, target in [(0, 1), (80, 3)]:
            stats = SimpleNamespace(
                depth_drafted=[80] * 3, depth_accepted=[accepted] * 3
            )
            self.assertEqual(DraftChoice().choose(stats), target)

    def test_request_local_state(self):
        x, y = DraftChoice(), DraftChoice()
        x.choose(SimpleNamespace(depth_drafted=[1], depth_accepted=[1]))
        self.assertEqual(y.seen, [0, 0, 0])


class Evidence(unittest.TestCase):
    def test_all_designs(self):
        for suite, count in zip(
            ("held", "quality", "complete", "context", "smoke", "recheck"),
            (16, 30, 6, 3, 1, 6),
        ):
            result = compare.compare(fixtures(suite))
            self.assertTrue(result["parity"])
            self.assertEqual(result["pairs"], count)
            self.assertEqual(result["median_speed_pct"], 5.0)

    def test_invalid_data(self):
        for key, value in dict(
            n=1,
            cached=1,
            greedy=False,
            checkpoint_index="bad",
            wall=0,
            t=float("nan"),
            p=20,
            policy="bogus",
            case_sha256="bad",
            finish="stop",
            g=20,
            cycles=None,
            comparable_sha256="invalid",
        ).items():
            with self.subTest(key=key):
                rows = fixtures()
                rows[1][key] = value
                with self.assertRaises(ValueError):
                    compare.compare(rows)

    def test_incomplete_duplicate_and_nondeterministic(self):
        rows = fixtures()
        for group in [rows[1:], rows + rows[:1], [], rows + fixtures("quality")]:
            with self.assertRaises(ValueError):
                compare.compare(group)
        with self.assertRaises(ValueError):
            compare.design("daily")

    def test_output_and_quality_regression(self):
        for key, value in [("comparable_sha256", "b" * 64), ("ok", False), ("g", 19)]:
            rows = fixtures("quality")
            rows[1][key] = value
            self.assertFalse(compare.compare(rows)["parity"])

    def test_tool_ids_only_are_ignored(self):
        def record(identifier, answer):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                benchmark.record(
                    "test",
                    {
                        "msg": {
                            "content": answer,
                            "tool_calls": [
                                {"id": identifier, "function": {"name": "run"}}
                            ],
                        }
                    },
                )
            self.assertNotIn(answer, out.getvalue())
            return json.loads(out.getvalue())["comparable_sha256"]

        self.assertEqual(record("one", "hello"), record("two", "hello"))
        self.assertNotEqual(record("one", "hello"), record("one", "world"))

    def test_synthetic_answers(self):
        for task, answer in cases.quality_cases():
            if task[0].startswith("工具"):
                msg = {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "query_stock",
                                "arguments": json.dumps(answer),
                            }
                        }
                    ]
                }
            else:
                msg = {
                    "content": answer if isinstance(answer, str) else json.dumps(answer)
                }
            self.assertTrue(cases.verify(msg, task[0], answer))
            self.assertFalse(cases.verify({"content": "wrong"}, task[0], answer))
        self.assertFalse(cases.verify({"content": "[true]"}, "筛选1", [1]))

    def test_slow_tail(self):
        rows = fixtures()
        for r in rows[1:6:2]:
            r["wall"] = 4
        self.assertFalse(compare.screen(compare.compare(rows)))


class Campaign(unittest.TestCase):
    def test_full_cycle_and_rotation(self):
        history = []
        for stage in range(len(sweep.STAGES)):
            for name in POLICIES:
                job = sweep.plan(history)
                self.assertEqual((job["stage"], job["policy"]), (stage, name))
                verdict = sweep.decision(
                    job, compare.compare(fixtures(job["suite"], name))
                )
                self.assertEqual(verdict, "review" if stage == 4 else "advance")
                history.append(dict(**job, status=verdict))
        self.assertEqual(sweep.plan(history)["round"], 2)
        self.assertEqual(sweep.plan(history)["policy"], "fast-start")

    def test_negative_result_does_not_advance(self):
        history = []
        for name in POLICIES:
            job = sweep.plan(history)
            s = compare.compare(fixtures("held", name))
            s["median_speed_pct"] = 1
            verdict = sweep.decision(job, s)
            self.assertEqual(verdict, "no-gain")
            history.append(dict(**job, status=verdict))
        self.assertEqual(sweep.plan(history)["stage"], 0)

    def test_quality_and_latency_gates(self):
        for suite in ["quality", "complete", "context"]:
            job = {"suite": suite, "policy": "balanced", "stage": 1}
            s = compare.compare(fixtures(suite))
            s["results"]["u"]["seconds"] *= 1.2
            self.assertEqual(sweep.decision(job, s), "latency")
            s["parity"] = False
            self.assertEqual(sweep.decision(job, s), "diverged")
        s = compare.compare(fixtures("context"))
        s["results"]["u"]["correct"] = 2
        self.assertEqual(sweep.decision(job, s), "retrieval")

    def test_skip_error_and_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(
                state_dir=Path(temp), plan=False, model_dir=None, python=None
            )
            with patch("sweep.guard", return_value="memory"):
                sweep.step(args)
            with (
                patch("sweep.guard", return_value=""),
                patch("sweep.fingerprint", return_value="pin"),
            ):
                with patch("sweep.trial", side_effect=RuntimeError):
                    with self.assertRaises(RuntimeError):
                        sweep.step(args)
                self.assertEqual(
                    json.loads((args.state_dir / "history.json").read_text())[
                        "history"
                    ],
                    [],
                )
                with patch("sweep.trial", return_value=compare.compare(fixtures())):
                    sweep.step(args)
            self.assertEqual(
                len(
                    json.loads((args.state_dir / "history.json").read_text())["history"]
                ),
                1,
            )
            self.assertIn("fast-start", (args.state_dir / "index.html").read_text())
            with (
                patch("sweep.guard", return_value=""),
                patch("sweep.fingerprint", return_value="changed"),
            ):
                with self.assertRaises(ValueError):
                    sweep.step(args)


if __name__ == "__main__":
    unittest.main()
