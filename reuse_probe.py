"""Shuffled Metal replays on real four-row activations, outside the live path."""

import json
import random
import time
from collections import Counter

from expert_reuse import Layer, MODES, MAPPED, expected_masks, gpu_map

REPEATS = 9
STARTS = (3, 11, 23)
FULL = ("stock", "mirror", *MODES)
GATE = ("stock", *MODES, *(mode + "_ready" for mode in MAPPED))
TESTS = (
    [("full", k) for k in FULL]
    + [("gate", k) for k in GATE]
    + [("map", k) for k in ("sorted", "pair", "group")]
)


STAGES = [
    (s, k)
    for s in ("gate", "pre", "post", "full")
    for k in ("stock", "whole", "tile", "vote2")
]


BINDINGS = [
    (s, k)
    for s in ("gate", "full")
    for k in (
        "stock",
        "whole",
        "tile",
        "vote2",
        "tile-bound",
        "vote2-bound",
        "vote4x1-bound",
        "sorted-bound",
        "pair-bound",
    )
]
SCHEDULES = (TESTS, TESTS, STAGES, BINDINGS)


def check_bits(mx, values, expected):
    if len(values) != 40 or len(expected) != 40:
        raise RuntimeError("Incomplete layer group")
    checks = []
    for a, b in zip(values, expected):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise RuntimeError("Layer metadata changed")
        checks.append(mx.array_equal(mx.view(a, mx.uint16), mx.view(b, mx.uint16)))
    if not mx.all(mx.stack(checks)).item():
        raise RuntimeError("Changed routed expert bits")


def replay(batch, cycle, run):
    import mlx.core as mx
    from omlx.patches import qwen35_moe_routed_decode as m

    if len(batch) != 40 or any(x.shape != (1, 4, 2048) for _, x, _ in batch):
        raise RuntimeError("Unsupported captured window")
    ref = [y for _, _, y in batch]
    mx.eval(ref, [x for _, x, _ in batch])
    original_down = m._window_down
    original_window = m.routed_window
    captured = []

    def capture(plan, h, ids, scores):
        captured.append((plan, h, ids, scores))
        return original_down(plan, h, ids, scores)

    def full():
        return [
            m.routed_verify_window(layer, x).reshape(x.shape) for layer, x, _ in batch
        ]

    try:
        m._window_down = capture
        check_bits(mx, full(), ref)
    finally:
        m._window_down = original_down
    if len(captured) != 40 or len({id(p) for p, _, _, _ in captured}) != 40:
        raise RuntimeError("Missing fused verifier plans")

    layers = {}
    inputs, hidden, ids = [], [], []
    maps = {1: [], 2: [], 4: []}
    histogram = Counter()
    for (block, x, _), (plan, h, index, _) in zip(batch, captured):
        layer = Layer(block, plan)
        if run == 3:
            layer.verify_bindings()
        layers[id(plan)] = layer
        inputs.append((layer, x.reshape(4, 2048), index))
        hidden.append(h)
        ids.append(index)
        host = index.tolist()
        histogram.update(Counter(v for row in host for v in row).values())
        for cap, ready in maps.items():
            gpu = gpu_map(index, cap)
            if gpu.tolist() != expected_masks(host, cap):
                raise RuntimeError("Invalid GPU slot assignment")
            ready.append(gpu)

    def grouped(plan, x, indices, scores):
        nonlocal hits
        hits += 1
        h = layers[id(plan)].gate(x, indices, "stock" if mode == "mirror" else mode)
        return h if scope == "pre" else original_down(plan, h, indices, scores)

    # Remove exactly the native down/combine stage from the replay, or
    # start with materialized routing and keep that stage instead.
    def keep_gate(plan, h, indices, scores):
        return h

    def post():
        return [
            original_down(layer.plan, layer.gate(x, index, mode), index, c[3]).reshape(
                1, 4, 2048
            )
            for (layer, x, index), c in zip(inputs, captured)
        ]

    # Warm every shape twice. Only compare after materialization and
    # outside each timer. A precomputed map is an attribution control.
    rng = random.Random(10423 + cycle + 1009 * run)
    samples = []
    for rep in range(-2, REPEATS):
        order = SCHEDULES[run].copy()
        rng.shuffle(order)
        for scope, label in order:
            mode, _, ready = label.partition("_")
            cap = MODES[mode][0] if mode in MODES else None
            hits = 0
            try:
                if scope == "pre":
                    m._window_down = keep_gate
                if scope in ("pre", "full") and mode != "stock":
                    m.routed_window = grouped
                mx.synchronize()
                start = time.perf_counter_ns()
                if scope == "full":
                    outputs = full()
                elif scope == "pre":
                    outputs = [
                        m.routed_verify_window(layer, x) for layer, x, _ in batch
                    ]
                elif scope == "post":
                    outputs = post()
                elif scope == "gate":
                    outputs = [
                        layer.gate(x, index, mode, maps[cap][i] if ready else None)
                        for i, (layer, x, index) in enumerate(inputs)
                    ]
                else:
                    outputs = [gpu_map(index, cap) for index in ids]
                mx.eval(outputs)
                ms = (time.perf_counter_ns() - start) / 1e6
            finally:
                m.routed_window = original_window
                m._window_down = original_down
            if scope in ("pre", "full") and mode != "stock" and hits != 40:
                raise RuntimeError("Silent kernel fallback")
            target = (
                ref
                if scope in ("full", "post")
                else hidden
                if scope in ("gate", "pre")
                else maps[cap]
            )
            check_bits(mx, outputs, target)
            if rep >= 0:
                samples.append([scope, label, rep, ms])

    with open("moe-results", "a") as out:
        print(
            json.dumps(
                dict(
                    **({"checked_bindings": len(layers) * 3} if run == 3 else {}),
                    cycle=cycle,
                    run=run,
                    layers=len(batch),
                    exact=True,
                    occurrences=[histogram[i] for i in range(1, 5)],
                    maps=sum(map(len, maps.values())),
                    measurements=samples,
                )
            ),
            file=out,
        )
