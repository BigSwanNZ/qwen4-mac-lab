"""Replay large target layers without substituting tensors into the live request."""

from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path
import random
from time import perf_counter_ns
from unittest.mock import patch

import bulk_metal

REPS = 8
LAYERS = (2, 37)
PARTS = {
    "experts": (
        "route",
        "sort",
        "expand",
        "gate",
        "silu",
        "down",
        "combine",
        "shared",
        "packed",
        "indirect",
        "native",
        "mirror",
    ),
    "gdn": (
        "qkv",
        "z",
        "controls",
        "input",
        "conv",
        "recur",
        "norm",
        "output",
        "direct",
        "native",
        "modified",
        "merged",
        "dense",
    ),
}


def schedule(seed, stage):
    rng = random.Random(seed)
    for _ in range(REPS // 2):
        names = list(PARTS[stage])
        rng.shuffle(names)
        yield from names
        yield from reversed(names)


def run(k, one, record):
    import cold_map

    marker = Path(k, "bulk-on")
    path = Path(k, "bulk-records")
    try:
        for task, expected, rep, mode in cold_map.plan():
            if rep != 0:
                continue
            path.write_text("")
            marker.write_text(task[0])
            row = one(k, task, 256, rep)
            row["ok"] = (
                row["msg"].get("content") or ""
            ).strip().splitlines() == expected
            row["layers"] = [json.loads(s) for s in path.read_text().splitlines()]
            record({"K": "bulk", "7": "streamcost", "8": "gatecost"}[k], row)
    finally:
        marker.unlink(missing_ok=True)


def compare(mx, ref, alt):
    bits = []
    for a, b in zip(ref, alt, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise RuntimeError("Mismatched tensor layout")
        bits.append(mx.array_equal(mx.view(a, mx.uint8), mx.view(b, mx.uint8)))
    return mx.stack(bits).tolist()


def measure(mx, stage, seed, tasks):
    if tuple(tasks) != PARTS[stage]:
        raise RuntimeError("Missing replay stage")

    def one(call):
        start = perf_counter_ns()
        result = call()
        mx.eval(result)
        mx.synchronize()
        return perf_counter_ns() - start

    for call in tasks.values():
        one(call)
    return [one(tasks[name]) for name in schedule(seed, stage)]


def moe(block, x, live, seed, *, stream=None):
    import mlx.core as mx
    from omlx.patches import qwen35_moe_weighted_sum as m

    sw = block.switch_mlp
    if sw.training or not m._should_route(block, x, False, 1024):
        raise RuntimeError("Unexpected prefill experts")
    weighted = m._native_weighted_sum()
    native = m._native_switch_weighted_sum
    captured = []

    def capture(switch, tokens, ids, scores, fn):
        y = native(switch, tokens, ids, scores, fn)
        captured.append((ids, scores, y))
        return y

    with patch.object(m, "_native_switch_weighted_sum", capture):
        reference = m._fast_moe(block, x, False)
    [(ids, scores, mixed)] = captured

    def route():
        probs = mx.softmax(block.gate(x), axis=-1, precise=True)
        indices = mx.argpartition(probs, -block.top_k, axis=-1)[..., -block.top_k :]
        weight = mx.take_along_axis(probs, indices, axis=-1)
        if block.norm_topk_prob:
            weight = weight / mx.sum(weight, axis=-1, keepdims=True)
        return indices, weight

    def order(chosen):
        return m.sort_routes(mx.expand_dims(x, (-2, -3)), chosen)

    tokens, rows, experts, inverse = order(ids)
    expanded = tokens[rows]
    proj = sw.gate_up_proj

    def gate(inp, idx):
        return proj(inp, idx, sorted_indices=True)

    def act(projected):
        left, right = mx.split(projected, 2, axis=-1)
        return sw.activation(right, left)

    def down(v, idx):
        return sw.down_proj(v, idx, sorted_indices=True)

    def blend(z, inv, weights):
        return weighted(
            mx.contiguous(z),
            mx.contiguous(inv.astype(mx.uint32)),
            mx.contiguous(weights.astype(mx.float32)),
        )

    def shared():
        return mx.sigmoid(block.shared_expert_gate(x)) * m._call_shared_expert(
            block, x, False
        )

    def mirror():
        inds, weights = route()
        t, r, e, inv = order(inds)
        y = down(act(gate(t[r], e)), e)
        return blend(y, inv, weights) + shared()

    def indirect():
        return bulk_metal.indirect(proj, tokens, rows, experts)

    if ids.shape != scores.shape or ids.shape != (1, x.shape[1], 8):
        raise RuntimeError("Unexpected prefill routing shape")
    pair = gate(expanded, experts)
    activated = act(pair)
    result = down(activated, experts)
    combined = blend(result, inverse, scores)
    mx.eval(
        [reference, live, pair, result, combined, activated, expanded, rows, experts]
    )
    proof = compare(
        mx,
        [live, ids, scores, mixed, live, live],
        [reference, *route(), combined, combined + shared(), mirror()],
    )
    if not all(proof):
        raise RuntimeError(f"Unverified expert reconstruction {proof}")
    if stream:
        import stream_probe

        if any(
            (p.bits, p.group_size, p.mode) != (6, 64, "affine")
            for p in (proj, sw.down_proj)
        ):
            raise RuntimeError("Unexpected routed projection")
        return stream_probe.experts(
            mx,
            seed,
            proof,
            x,
            live,
            route,
            order,
            gate,
            act,
            down,
            blend,
            shared,
            [pair, activated, result],
            lambda: m._fast_moe(block, x, False),
        )
    test = compare(mx, [pair], [indirect()])
    hist = mx.zeros((256,), mx.int32).at[experts].add(1)
    shape = [
        int(proj.bits),
        int(sw.down_proj.bits),
        int(proj.group_size),
        int(sw.down_proj.group_size),
        pair.shape[-1],
        int(mx.sum(hist > 0).item()),
        int(mx.max(hist).item()),
    ]
    tasks = dict(
        route=route,
        sort=lambda: order(ids),
        expand=lambda: tokens[rows],
        gate=lambda: gate(expanded, experts),
        silu=lambda: act(pair),
        down=lambda: down(activated, experts),
        combine=lambda: blend(result, inverse, scores),
        shared=shared,
        packed=lambda: gate(tokens[rows], experts),
        indirect=indirect,
        native=lambda: m._fast_moe(block, x, False),
        mirror=mirror,
    )
    return dict(
        layout=shape, proof=proof, test=test, times=measure(mx, "experts", seed, tasks)
    )


def gdn(block, x, before, live, seed, *, stream=None):
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5 import language as lang
    from omlx.patches import qwen35_gdn_prework as g

    conv, norm = g._qwen4_prefill_kernels()
    stock = lang.gated_delta_update
    captured = {}

    def trace(label, fn):
        def call(*a, **kw):
            if label in captured:
                raise RuntimeError("Repeated recurrence")
            captured[label] = a, kw
            return fn(*a, **kw)

        return call

    def core():
        state = list(before)
        y = g._qwen4_prefill(block, x, state)
        return [y, *state]

    with (
        patch.object(
            g,
            "_qwen4_prefill_kernels",
            lambda: (trace("conv", conv), trace("norm", norm)),
        ),
        patch.object(lang, "gated_delta_update", trace("recur", stock)),
    ):
        ref = core()
    _, ci = captured["conv"]
    args, kw = captured["recur"]
    _, ni = captured["norm"]

    def input_proj():
        return [block.in_proj_qkv(x), block.in_proj_z(x), *block._project_gates(x)]

    pre = conv(**ci)
    post = norm(**ni)[0]
    y = block.out_proj(post)
    mx.eval([*live, *ref, *pre, post, y, *ci["inputs"], *ni["inputs"], *args])
    proof = compare(mx, [*live, *args[:3], ref[1], ref[0]], [*ref, *pre, y])
    if not all(proof):
        raise RuntimeError(f"Unverified recurrent reconstruction {proof}")

    if stream:
        import stream_probe

        return stream_probe.delta(
            mx,
            seed,
            proof,
            block,
            x,
            live,
            before,
            [ci["inputs"][0], ni["inputs"][1], args[4], args[3]],
            g._qwen4_prefill,
            full_controls=stream == "gates",
        )

    def direct():
        return bulk_metal.direct(*args, **kw)

    def wrapped(fn):
        with patch.object(lang, "gated_delta_update", fn):
            return core()

    def modified():
        return wrapped(bulk_metal.direct)

    test = compare(mx, [ni["inputs"][0], ref[-1], *ref], [*direct(), *modified()])
    packed, materialized = bulk_metal.stacked(block)
    actual = [ci["inputs"][0], ni["inputs"][1], args[4], args[3]]
    proof += compare(mx, actual, input_proj())
    if not all(proof):
        raise RuntimeError("Changed input projections")
    test += compare(mx, actual, packed(x))
    test += compare(mx, actual, materialized(x))
    tasks = dict(
        qkv=lambda: block.in_proj_qkv(x),
        z=lambda: block.in_proj_z(x),
        controls=lambda: block._project_gates(x),
        input=input_proj,
        conv=lambda: conv(**ci),
        recur=lambda: stock(*args, **kw),
        norm=lambda: norm(**ni),
        output=lambda: block.out_proj(post),
        direct=direct,
        native=lambda: wrapped(stock),
        modified=modified,
        merged=lambda: packed(x),
        dense=lambda: materialized(x),
    )
    return dict(proof=proof, test=test, times=measure(mx, "gdn", seed, tasks))


def install(*, stream=None):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    verify = bg._run_verify_cycle_chain

    @wraps(verify)
    def start(*args, **kwargs):
        bg._run_verify_cycle_chain = verify
        attach(stream=stream)
        return verify(*args, **kwargs)

    bg._run_verify_cycle_chain = start


def attach(*, stream=None):
    from mlx_vlm.models.qwen4_exp import language as q
    from omlx.patches import qwen35_gdn_prework as g

    marker = Path("bulk-on")
    current = ContextVar("bulk-layer", default=None)
    model = q.Qwen4ExpModel.__call__
    delta = q.Qwen4ExpGatedDeltaNet.__call__
    experts = q.Qwen3_5MoeSparseMoeBlock.__call__
    counts = {}

    @wraps(model)
    def outer(obj, x, *a, **kw):
        if x is None or x.shape[1] < 1024 or not marker.exists():
            return model(obj, x, *a, **kw)
        name = marker.read_text()
        i = counts.get(name, 0)
        counts[name] = i + 1
        last = {"buoys": 2, "cold1316": 8}[name]
        if i not in (0, last // 2, last):
            return model(obj, x, *a, **kw)
        selected = {}
        for j in LAYERS:
            selected[id(obj.layers[j].mlp)] = selected[
                id(obj.layers[j].linear_attn)
            ] = j
        token = current.set((i, selected, last * 1000 + i * 100))
        try:
            return model(obj, x, *a, **kw)
        finally:
            current.reset(token)

    def site(obj, x, stage, probe):
        index, selected, base = current.get()
        layer = selected[id(obj)]
        rec = probe(base + layer)
        with open("bulk-records", "a") as f:
            print(
                json.dumps(
                    dict(chunk=index, rows=x.shape[1], layer=layer, stage=stage, **rec),
                    allow_nan=False,
                ),
                file=f,
            )

    @wraps(delta)
    def watch_delta(obj, x, *a, **kw):
        info = current.get()
        if info is None or id(obj) not in info[1]:
            return delta(obj, x, *a, **kw)
        cache = kw["cache"]
        if not g._qwen4_prefill_eligible(obj, x, kw["mask"], cache):
            raise RuntimeError("No fused prefill")
        before = [cache[0], cache[1]]
        y = delta(obj, x, *a, **kw)
        site(
            obj,
            x,
            "gdn",
            lambda seed: gdn(
                obj, x, before, [y, cache[0], cache[1]], seed, stream=stream
            ),
        )
        return y

    @wraps(experts)
    def watch_experts(obj, x, *a, **kw):
        y = experts(obj, x, *a, **kw)
        info = current.get()
        if stream != "gates" and info is not None and id(obj) in info[1]:
            site(obj, x, "experts", lambda seed: moe(obj, x, y, seed, stream=stream))
        return y

    q.Qwen4ExpModel.__call__ = outer
    q.Qwen4ExpGatedDeltaNet.__call__ = watch_delta
    q.Qwen3_5MoeSparseMoeBlock.__call__ = watch_experts
