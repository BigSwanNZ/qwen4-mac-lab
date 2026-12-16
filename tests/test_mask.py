import unittest
from types import SimpleNamespace

from compare import compare
from qsa_mask import eligible
from test_lab import fixtures


def selection(length, rows=4, batch=1, padded=False):
    return SimpleNamespace(
        key_len=length,
        query_ends=SimpleNamespace(shape=(batch, rows)),
        zero_padding=not padded,
    )


def trial(suite):
    records = fixtures(suite)
    for row in records:
        if row["k"] == "u":
            row.update(k="m", policy=None, tile_active=suite != "context")
    return records


class Mask(unittest.TestCase):
    def test_dense_and_sparse_boundary(self):
        for rows in (3, 4):
            for length in (rows, 127, 128, 129, 2048, 2049, 2050, 2051):
                self.assertTrue(eligible(selection(length, rows), 4, 512))
            for length in (0, rows - 1, 2052, 10607):
                self.assertFalse(eligible(selection(length, rows), 4, 512))

    def test_special_cases_use_reference(self):
        for sample in (
            selection(20, 1),
            selection(20, 2),
            selection(20, 5),
            selection(20, batch=2),
            selection(20, padded=True),
            selection(None),
        ):
            self.assertFalse(eligible(sample, 4, 512))
        self.assertFalse(eligible(selection(24), 8, 512))
        self.assertFalse(eligible(selection(24), 4, 256))

    def test_missing_or_misplaced_activation(self):
        for suite in ("smoke", "held", "complete", "context", "recheck"):
            data = trial(suite)
            self.assertTrue(compare(data, candidate="m")["parity"])
            data[1]["tile_active"] = not data[1]["tile_active"]
            with self.assertRaises(ValueError):
                compare(data, candidate="m")
            del data[1]["tile_active"]
            with self.assertRaises(ValueError):
                compare(data, candidate="m")

    def test_quality_allows_short_generation_fallback(self):
        data = trial("quality")
        data[1]["tile_active"] = False
        self.assertTrue(compare(data, candidate="m")["parity"])


class Audit(unittest.TestCase):
    def test_full_audit_and_regression(self):
        from compare import audit

        data = [
            row
            for suite in ("held", "quality", "complete", "context")
            for row in trial(suite)
        ]
        result = audit(data, candidate="m")
        self.assertTrue(result["parity"])
        self.assertEqual(result["pairs"], 55)
        data[1]["comparable_sha256"] = "c" * 64
        self.assertFalse(audit(data, candidate="m")["parity"])
        with self.assertRaises(ValueError):
            audit(data[:-1], candidate="m")
        with self.assertRaises(ValueError):
            audit(trial("held"), candidate="m")

    def test_mixed_policies(self):
        from compare import audit

        rows = fixtures("held", "fast-start")
        for suite in ("quality", "complete", "context"):
            rows.extend(fixtures(suite))
        with self.assertRaises(ValueError):
            audit(rows)


class Replay(unittest.TestCase):
    def test_threshold_and_coverage(self):
        from tile_proof import check_records

        dense = dict(cycle=2, equal=True, arrays=100, hits=10, max_key=2051)
        sparse = dict(cycle=9, equal=True, arrays=100, hits=0, max_key=None)
        check_records("context71", [dense, sparse])
        check_records("zh", [dense])
        check_records("context390", [sparse])
        for rows in (
            [],
            [dense],
            [sparse],
            [dense, sparse, sparse],
            [dict(dense, max_key=2052), sparse],
            [dict(dense, equal=False), sparse],
            [dict(dense, arrays=2), sparse],
        ):
            with self.assertRaises(ValueError):
                check_records("context71", rows)

    def test_state_structure_and_metadata(self):
        from tile_proof import same_tree

        mx = SimpleNamespace(array=bytes)
        self.assertTrue(
            same_tree(mx, [(None, 10, {"offset": 3})], [(None, 10, {"offset": 3})], [])
        )
        self.assertFalse(same_tree(mx, [(None, 10)], [(None, 11)], []))
        self.assertFalse(same_tree(mx, [(None, 10)], [(None,)], []))
        self.assertFalse(same_tree(mx, [(None, 10)], [(None, 10.0)], []))


class Tile(unittest.TestCase):
    def test_limit_and_tile_shape(self):
        from qsa_tile import eligible

        for rows in (3, 4):
            self.assertTrue(eligible(rows, 2051, 4, 512))
            self.assertFalse(eligible(rows, 2052, 4, 512))
            self.assertFalse(eligible(rows, rows - 1, 4, 512))
        for v in [
            (2, 100, 4, 512),
            (5, 100, 4, 512),
            (4, None, 4, 512),
            (4, 100, 8, 512),
            (4, 100, 4, 128),
        ]:
            self.assertFalse(eligible(*v))
