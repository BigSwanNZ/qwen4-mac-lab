import unittest
from types import SimpleNamespace
from unittest.mock import patch
import profile_report
import sweep


def trace():
    rows = []
    for name in ["zh", "py", "plan", "context390"]:
        rows.append(dict(suite="profile", name=name, cached=0, p=10))
        rows.append(
            dict(suite="trace", case=name, depth=3, i=6, ms=16, head=3, verify=12)
        )
        if name in ("zh", "context390"):
            values = [["full", 12, True, 0] for _ in range(10)]
            for label in profile_report.LABELS:
                values.extend([[label, 8, True, 40] for _ in range(5)])
            rows.append(dict(suite="trace", case=name, replay=values))
    return rows


class Profile(unittest.TestCase):
    def test_marginal_cost(self):
        report = profile_report.summarize(trace())
        self.assertEqual(report["zh"]["marginal_ms"]["moe"], 4)
        self.assertEqual(report["context390"]["replays"], 30)

    def test_bad_replay(self):
        rows = trace()
        rows[-1]["replay"][0][2] = False
        with self.assertRaises(ValueError):
            profile_report.summarize(rows)
        rows[-1]["replay"].pop(0)
        with self.assertRaises(ValueError):
            profile_report.summarize(rows)

    def test_batch_stops_on_skip(self):
        with (
            patch("sweep.step", side_effect=[False, True]) as step,
            patch("sweep.time.sleep"),
        ):
            sweep.run_batch(SimpleNamespace(steps=8, night_batch=False))
            self.assertEqual(step.call_count, 2)

    def test_gpu_available(self):
        with patch(
            "sweep.subprocess.run",
            return_value=SimpleNamespace(stdout='"Device Utilization %"=42'),
        ):
            self.assertEqual(sweep.gpu_utilization(), 42)
