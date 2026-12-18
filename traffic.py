"""Loaded projection storage and Metal read calibration, never hardware counters."""

from collections import Counter, defaultdict
from functools import lru_cache
from time import perf_counter_ns as clock

# Entries per invocation. Routed linears list storage per expert. Omit embedding
# lookups, cache and state arrays, convolution, normalizers and runtime scratch.
FAMILIES = {
    "hc.down": (81, 3, 256, 8192, 8, 64),
    "hc.up": (81, 3, 8192, 256, 8, 64),
    "hc.inject": (80, 2, 4, 8192, 8, 64),
    "router": (40, 1, 256, 2048, 16, 0),
    "shared.gate": (40, 1, 1, 2048, 8, 64),
    "shared.gate_up": (80, 2, 512, 2048, 8, 128),
    "shared.down": (40, 1, 2048, 512, 8, 128),
    "expert.gate_up": (40, 1, 1024, 2048, 6, 64),
    "expert.down": (40, 1, 2048, 512, 6, 64),
    "gdn.qkv": (30, 0, 8192, 2048, 8, 64),
    "gdn.z": (30, 0, 4096, 2048, 8, 64),
    "gdn.controls": (60, 0, 32, 2048, 8, 64),
    "gdn.out": (30, 0, 2048, 4096, 8, 64),
    "qsa.q": (10, 1, 8192, 2048, 8, 64),
    "qsa.kv": (20, 2, 512, 2048, 8, 64),
    "qsa.out": (10, 1, 2048, 4096, 8, 64),
    "qsa.index": (10, 1, 640, 2048, 8, 64),
    "ple.key": (1, 0, 8192, 2048, 8, 64),
    "ple.value": (1, 0, 2048, 2048, 8, 64),
    "fc.embedding": (0, 1, 2048, 2048, 8, 64),
    "fc.hidden": (0, 1, 2048, 2048, 8, 64),
    "vocabulary": (1, 1, 248320, 2048, 8, 64),
}
PASSES = 8
SAMPLES = 9


def size(name):
    _, _, out, dim, bits, group = FAMILIES[name]
    meta = out * dim * 2 // group if group else 0
    return [out * dim * bits // 8, meta, meta]


def discover(model, head):
    """Read the actual MLX buffers. Avoid double-counting split expert aliases."""
    import mlx.core as mx

    seen = defaultdict(list)

    def add(name, layer):
        a = layer.weight
        _, _, out, dim, bits, group = FAMILIES[name]
        prefix = (256,) if name.startswith("expert.") else ()
        if not group:
            if a.dtype != mx.bfloat16 or a.shape != (out, dim):
                raise RuntimeError("Expected dense router")
            v = [a.nbytes, 0, 0]
        else:
            if not (
                layer.mode == "affine"
                and layer.bits == bits
                and layer.group_size == group
                and a.dtype == mx.uint32
                and a.shape == prefix + (out, dim * bits // 32)
                and layer.scales.dtype == layer.biases.dtype == mx.bfloat16
                and layer.scales.shape
                == layer.biases.shape
                == prefix + (out, dim // group)
            ):
                raise RuntimeError("Unexpected projection layout in " + name)
            v = [
                z.nbytes // (256 if prefix else 1)
                for z in (a, layer.scales, layer.biases)
            ]
        if v != size(name):
            raise RuntimeError("Packed layout changed")
        seen[name].append(v)

    def mix(m):
        add("hc.down", m.input_mix_weight_down)
        add("hc.up", m.input_mix_weight_up)
        if "block_inject_weight" in m:
            add("hc.inject", m.block_inject_weight)

    for layer in model.layers:
        mix(layer.attn_hyper_connection)
        mix(layer.mlp_hyper_connection)
        if "ple" in layer:
            add("ple.key", layer.ple.key_proj)
            add("ple.value", layer.ple.value_proj)
        if layer.is_linear:
            g = layer.linear_attn
            add("gdn.qkv", g.in_proj_qkv)
            add("gdn.z", g.in_proj_z)
            add("gdn.controls", g.in_proj_a)
            add("gdn.controls", g.in_proj_b)
            add("gdn.out", g.out_proj)
        else:
            a = layer.self_attn
            add("qsa.q", a.q_proj)
            add("qsa.kv", a.k_proj)
            add("qsa.kv", a.v_proj)
            add("qsa.out", a.o_proj)
            add("qsa.index", a.indexer.index_qk_proj)
        m = layer.mlp
        if m.top_k != 8:
            raise RuntimeError("Unexpected expert count")
        add("router", m.gate)
        add("shared.gate", m.shared_expert_gate)
        add("shared.gate_up", m.shared_expert.gate_proj)
        add("shared.gate_up", m.shared_expert.up_proj)
        add("shared.down", m.shared_expert.down_proj)
        add("expert.gate_up", m.switch_mlp.gate_up_proj)
        add("expert.down", m.switch_mlp.down_proj)
    mix(model.hyper_connection_mixer)
    if "fc_hidden" in model:
        add("fc.embedding", model.fc_embedding)
        add("fc.hidden", model.fc_hidden)
    add("vocabulary", head)
    return {name: [len(values), *values[0]] for name, values in seen.items()}


def route_counts(calls, previous):
    """Observe unique indices per layer without persisting IDs or activations."""
    if len(calls) != 40 or len({id(plan) for plan, _ in calls}) != 40:
        raise RuntimeError("Expected all 40 target layers")
    current = {}
    adjacent = 0
    for plan, arr in calls:
        rows = arr.tolist()
        if len(rows) != 4 or any(
            len(row) != 8 or len(set(row)) != 8 or min(row) < 0 or max(row) >= 256
            for row in rows
        ):
            raise RuntimeError("Unexpected expert choices")
        current[id(plan)] = set().union(*rows)
        adjacent += sum(len(set(rows[i]) | set(rows[i + 1])) for i in (0, 2))
    if previous and previous.keys() != current.keys():
        raise RuntimeError("Changed routing order")
    overlap = sum(
        len(selected & previous.get(key, set())) for key, selected in current.items()
    )
    hist = Counter(len(ids) for ids in current.values())
    return [adjacent, overlap, *[hist[n] for n in range(8, 33)]], current


# A SIMD group reads 1024 packed words. Every word contributes to a checksum.
SOURCE = r"""
    uint tid = thread_position_in_grid.x;
    uint block = tid >> 5;
    uint lane = tid & 31;
    const device uint4 *src = (const device uint4 *) data;
    uint4 acc = uint4(0);
    #pragma clang loop unroll(full)
    for (uint k=0; k<8; ++k)
        acc += src[block * 256 + k * 32 + lane];
    uint sum = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
    if (lane == 0) checks[block] = sum;
"""


@lru_cache(None)
def kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="q4_lab_stream_read",
        input_names=["data"],
        output_names=["checks"],
        source=SOURCE,
    )


def bandwidth(mx, head):
    weight = head.weight
    if (
        weight.dtype != mx.uint32
        or weight.nbytes != size("vocabulary")[0]
        or weight.size % 8192
    ):
        raise RuntimeError("Unexpected read geometry")

    def one(data):
        return kernel()(
            inputs=[data],
            grid=(weight.size // 32, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(weight.size // 1024,)],
            output_dtypes=[mx.uint32],
        )[0]

    ref = mx.sum(weight.reshape(-1, 1024), axis=1)
    if ref.dtype != mx.uint32 or not mx.array_equal(ref, one(weight)).item():
        raise RuntimeError("Stream proof failed")
    samples = []
    for i in range(SAMPLES + 1):
        results = []
        for _ in range(PASSES):
            src = mx.depends(weight, results[-1]) if results else weight
            results.append(one(src))
        mx.synchronize()
        start = clock()
        mx.eval(results)
        mx.synchronize()
        elapsed = clock() - start
        if not mx.all(mx.stack([mx.array_equal(y, ref) for y in results])).item():
            raise RuntimeError("Incomplete packed read")
        if i:
            samples.append(elapsed)
    return samples
