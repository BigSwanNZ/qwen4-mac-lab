"""Compare a verifier forward using identical, disposable cache copies."""

from functools import wraps
import json
from types import SimpleNamespace

from replay_cache import copy_cache


def check_records(case, probes):
    if not probes or any(
        row["equal"] is not True or row["arrays"] < 3 for row in probes
    ):
        raise ValueError("Incomplete or unequal model replay")
    if len(set(row["cycle"] for row in probes)) != len(probes):
        raise ValueError("Duplicate replay cycle")
    flags = {bool(row["hits"]) for row in probes}
    expected = {"zh": {True}, "context71": {True, False}, "context390": {False}}
    if flags != expected[case]:
        raise ValueError(f"Missing activation or fallback for {case}")
    for row in probes:
        if row["hits"] and not 3 <= row["max_key"] < 2052:
            raise ValueError("Tile used outside the dense prefix")


def same_tree(mx, x, y, checks):
    if type(x) is not type(y):
        return False
    if isinstance(x, mx.array):
        if x.shape != y.shape or x.dtype != y.dtype:
            return False
        checks.append(mx.array_equal(x, y))
        return True
    if isinstance(x, (tuple, list)):
        return len(x) == len(y) and all(
            same_tree(mx, a, b, checks) for a, b in zip(x, y)
        )
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(
            same_tree(mx, x[k], y[k], checks) for k in x
        )
    return x == y


def install_probe(active, bg, mx, extra=None):
    forward = bg._call_backbone_captured

    def snapshot(items):
        return [
            (c.state, getattr(c, "offset", None), getattr(c, "index_offset", None))
            for c in items
        ]

    @wraps(forward)
    def probe(model, inputs, cache, *args, **kwargs):
        state = active.get()
        if (
            state is not None
            and int(state.stats.cycles) % 7 == 2
            and inputs.shape[1] == 4
        ):
            baseline, candidate = copy_cache(cache), copy_cache(cache)
            scratch = SimpleNamespace(_q4_tile_seen=True, _q4_tile_probe=[])
            token = active.set(None)
            try:
                first = forward(model, inputs, baseline, *args, **kwargs)
                mx.eval(first[0], first[1])
                active.set(scratch)
                second = forward(model, inputs, candidate, *args, **kwargs)
                mx.eval(second[0], second[1])
            finally:
                active.reset(token)
            checks = []
            consistent = same_tree(
                mx,
                (first[:2], snapshot(baseline)),
                (second[:2], snapshot(candidate)),
                checks,
            )
            if not consistent or len(checks) < 3 or not mx.all(mx.stack(checks)).item():
                raise RuntimeError("Verifier or cache mismatch")
            hits = scratch._q4_tile_probe
            record = dict(
                cycle=int(state.stats.cycles),
                equal=True,
                arrays=len(checks),
                hits=len(hits),
                max_key=max(hits, default=None),
            )
            if extra is not None:
                record.update(
                    extra(
                        bg,
                        mx,
                        model,
                        cache,
                        baseline,
                        candidate,
                        (first, second),
                        record["cycle"],
                    )
                )
            with open("proof.jsonl", "a") as out:
                print(json.dumps(record), file=out)
        return forward(model, inputs, cache, *args, **kwargs)

    bg._call_backbone_captured = probe
