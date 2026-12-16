import unittest
from verify_snapshot import check


class Snapshot(unittest.TestCase):
    def test_published_measurements(self):
        data = check()
        self.assertEqual(sum(s["pairs"] for s in data.values()), 71)
        self.assertTrue(all(s["parity"] for s in data.values()))
        for k in "au":
            self.assertEqual(data["short"]["results"][k]["correct"], 23)
            self.assertEqual(data["long"]["results"][k]["correct"], 3)
        self.assertEqual(data["initial"]["faster"], 10)
        self.assertEqual(data["repeat"]["faster"], 6)


class MetalEvidence(unittest.TestCase):
    def test_published_qsa_audit(self):
        import json
        from pathlib import Path
        from compare import audit

        path = Path(__file__).resolve().parents[1] / "evidence/metal-tile.ndjson"
        result = audit(
            [json.loads(line) for line in path.read_text().splitlines()], candidate="m"
        )
        self.assertEqual(result["pairs"], 55)
        self.assertTrue(result["parity"])

    def test_published_tile_replays(self):
        import json
        from pathlib import Path
        from tile_proof import check_records

        path = Path(__file__).resolve().parents[1] / "evidence/metal-tile-proof.json"
        records = json.loads(path.read_text())
        self.assertEqual(
            [r["name"] for r in records], ["zh", "context71", "context390"]
        )
        for r in records:
            check_records(r["name"], r["probes"])

    def test_first_policy_screen(self):
        import json
        from pathlib import Path
        from schedule_qwen4 import POLICIES
        from compare import screen

        path = Path(__file__).resolve().parents[1] / "evidence/first-screen.json"
        rows = json.loads(path.read_text())
        self.assertEqual([r["policy"] for r in rows], list(POLICIES))
        for row in rows:
            self.assertEqual(row["pairs"], 16)
            self.assertEqual(row["matched"], 16)
            data = dict(
                suite="held",
                parity=True,
                baseline="a",
                candidate="u",
                faster=row["faster"],
                median_speed_pct=row["median_speed_pct"],
                results={
                    "a": {"p90_seconds": row["baseline_p90"]},
                    "u": {"p90_seconds": row["candidate_p90"]},
                },
            )
            self.assertEqual(row["decision"], "advance" if screen(data) else "no-gain")
