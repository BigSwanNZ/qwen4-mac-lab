"""Submission timing on disposable four-row chains and logical expert reads."""

from contextlib import contextmanager, ExitStack
import random
import time
from unittest.mock import patch

import traffic
from branch_replay import SITES


ARMS = ("stock", "hold", "burst", "layer", "mirror", "middle", "late")
REPS = 8
STALL = 0.002


def schedule(site):
    rng = random.Random(102913 + site)
    for _ in range(REPS // 2):
        order = list(ARMS)
        rng.shuffle(order)
        yield from order
        yield from reversed(order)


def policy(arm):
    if arm not in ARMS:
        raise ValueError("Unknown submission mode")
    if arm == "burst":
        return True, 1, 6
    if arm == "layer":
        return True, 40, 1
    return arm != "hold", 6, 3


def boundary_ids(arm):
    active, warm, interval = policy(arm)
    return [i for i in range(40) if active and (i < warm or i % interval == 0)]


class Trial:
    """Monitor explicit evaluation calls only during proof. Keep timing hooks matched."""

    def __init__(self, mx, bank, arm, proof):
        self.mx = mx
        self.bank = bank
        self.arm = arm
        self.proof = proof
        self.tests = []
        self.delay = 0
        self.seen = 0
        self.counts = [0, 0, 0]
        self.building = True

    def built(self):
        self.building = False

    @contextmanager
    def install(self, g, q, head):
        fields = ("_EAGER_DISPATCH", "_EAGER_DISPATCH_WARMUP", "_EAGER_DISPATCH_EVERY")
        if (
            tuple(getattr(q, k) for k in fields) != policy("stock")
            or q._EAGER_DISPATCH_MAX_ROWS < 4
        ):
            raise RuntimeError("Unsupported eager dispatch")
        orig = q.Qwen4ExpDecoderLayer.__call__
        pause = {"middle": 20, "late": 38}.get(self.arm)

        def step(layer, *args, **kw):
            if self.building:
                self.seen += 1
                if self.seen == pause:
                    start = time.perf_counter_ns()
                    time.sleep(STALL)
                    self.delay = time.perf_counter_ns() - start
            return orig(layer, *args, **kw)

        def monitor(fn, index):
            def call(*args, **kw):
                if self.building:
                    self.counts[index] += 1
                return fn(*args, **kw)

            return call

        with ExitStack() as stack:
            for key, value in zip(fields, policy(self.arm), strict=True):
                stack.enter_context(patch.object(q, key, value))
            if self.arm in ("mirror", "middle", "late"):
                stack.enter_context(
                    patch.object(q.Qwen4ExpDecoderLayer, "__call__", step)
                )
            if self.proof:
                for index, name in enumerate(("async_eval", "eval", "synchronize")):
                    stack.enter_context(
                        patch.object(
                            self.mx, name, monitor(getattr(self.mx, name), index)
                        )
                    )
            yield
        if (self.arm in ("mirror", "middle", "late") and self.seen != 40) or bool(
            pause
        ) != bool(self.delay):
            raise RuntimeError("Missing submission checkpoint")
        if self.proof:
            if self.counts != [len(boundary_ids(self.arm)), 0, 0]:
                raise RuntimeError(
                    f"Unexpected evaluation calls {self.arm} {self.counts}"
                )
            self.bank["calls"].append(self.counts)


def prepare(bg, batch, state, site):
    if site not in SITES:
        return {}
    import mlx.core as mx
    from joint_probe import measure

    lang = bg._mtp_language_model(batch.model)
    result = {}
    if site == 0:
        result["geometry"] = [
            traffic.discover(lang.model, lang.lm_head),
            traffic.discover(bg._mtp_module(lang), lang.lm_head),
        ]
        result["read"] = traffic.bandwidth(mx, lang.lm_head)
    result["replay"] = measure(bg, batch, state, site, dispatch=True)
    return result


@contextmanager
def observe(stats, details, copied):
    if copied:
        stats._traffic_previous = {}
        yield
        return
    from omlx.patches import qwen35_moe_routed_decode as m
    from mlx_vlm.models.qwen4_exp import language as q

    calls = []
    original = m._window_down
    ff = q._Qwen4Verifier._feed_forward
    inside = False

    def enter(*args, **kw):
        nonlocal inside
        inside = True
        try:
            return ff(*args, **kw)
        finally:
            inside = False

    def down(plan, h, indices, scores):
        if inside:
            calls.append((plan, indices))
        return original(plan, h, indices, scores)

    with (
        patch.object(q._Qwen4Verifier, "_feed_forward", enter),
        patch.object(m, "_window_down", down),
    ):
        yield
    counts, prev = traffic.route_counts(calls, getattr(stats, "_traffic_previous", {}))
    details["route"] = counts
    stats._traffic_previous = prev


def summarize(windows):
    first = windows[0][1]
    return dict(
        geometry=first["geometry"],
        read=first["read"],
        routes=[d.get("route") for _, d in windows],
        sites=[d["replay"] for _, d in windows if "replay" in d],
    )
