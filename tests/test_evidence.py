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
