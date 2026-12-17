"""GPU grouping and register reuse for the installed four-row MoE verifier.

This module is only called on captured inputs in a disposable replay. No
output is used by the generator. Compile against the installed runtime's
exact quantization and SwiGLU helpers. No dependency on MLX at import time.
"""

from functools import cache

# One SIMD group. Emit a bitmap for each leader, or a singleton at each
# expert-sorted rank. Bits always denote positions in the original 4 x 8.
MAP = r"""
    uint lane = thread_index_in_simdgroup;
    const uint key = ids[lane];
    uint same = 0, rank = 0;
    for (uint j = 0; j < 32; ++j) {
        const uint other = ids[j];
        if (other == key) same |= 1u << j;
        if (other < key || (other == key && j < lane)) ++rank;
    }
    if (LIMIT == 1) {
        leaders[rank] = 1u << lane;
        return;
    }
    const uint prior = popcount(same & ((1u << lane) - 1u));
    uint selected = 0;
    if (prior % LIMIT == 0) {
        uint tail = same & (0xffffffffu << lane);
        for (uint i = 0; i < LIMIT && tail != 0; ++i) {
            selected |= tail & (0u - tail);
            tail &= tail - 1u;
        }
    }
    leaders[lane] = selected;
"""

# Six packed bytes per lane for eight affine Q6 values. Each task loads
# the packed fragment, scale and bias once and uses the original qdot for
# every selected input. Preserve K traversal and each lane's summation.
GROUP = r"""
template <int COUNT, int R, typename T>
METAL_FUNC void grouped_q6(
    const device T* features, const device uchar* weights,
    const device T* factors, const device T* offsets, device T* hidden,
    uint members, uint expert_id, uint start, uint lane) {
    constexpr uint width = 2048, inner = 512;
    constexpr uint stride = 8 * inner + inner + 1;
    uint slot[COUNT];
    float total[COUNT][2 * R] = {};
    for (uint n = 0; n < COUNT; ++n) {
        slot[n] = ctz(members);
        members &= members - 1u;
    }
    for (uint k = 0; k < width; k += 256) {
        float values[COUNT][8], sums[COUNT];
        for (uint n = 0; n < COUNT; ++n) {
            const uint offset = (slot[n] / 8) * width + k + 8 * lane;
            sums[n] = rt::load_vector<T>(features + offset, values[n]);
        }
        for (uint j = 0; j < 2 * R; ++j) {
            const uint proj = (2 * expert_id + j / R) * inner + start + j % R;
            const uint col = proj * width + k + 8 * lane;
            const uint base = (col / 8) * 6;
            uchar pack[6];
            for (uint b = 0; b < 6; ++b) pack[b] = weights[base + b];
            float scale = factors[col / 64], bias = offsets[col / 64];
            for (uint n = 0; n < COUNT; ++n)
                total[n][j] += rt::qdot_n(pack, values[n], scale, bias, sums[n], 8);
        }
    }
    for (uint n = 0; n < COUNT; ++n) {
        for (uint j = 0; j < 2 * R; ++j) total[n][j] = simd_sum(total[n][j]);
        const uint pos = (slot[n] / 8) * stride + (slot[n] % 8) * inner + start;
        swiglu_store<T, R>(total[n], hidden + pos, lane);
    }
}
"""

# The shared expert still runs the unmodified installed path. After its
# early returns the remaining grid represents 32 slots x 128 tiles.
ROUTED = r"""
    }
    const uint task = uint(b * M + window_row);
    const uint index = task % 32;
    const uint start = (task / 32) * ROWS + simd_gid * RPS;
    const uint mask = leaders[index];
    if (mask == 0) return;
    const uint first = ctz(mask);
    const uint key = rhs[first];
    const uint count = popcount(mask);
    const device uchar* packed_w = (const device uchar*)w;
    if (count == 1) {
        const uint row = key * (2 * NI) + start;
        rt::qmv_rows<T, K, RPS, RPS>(
            packed_w, scales, biases, row, packed_w, scales, biases, row + NI,
            x + (first / TOPK) * K, simd_lid, result);
        const uint pos = (first / TOPK) * (TOPK * NI + NS + 1)
                       + (first % TOPK) * NI + start;
        swiglu_store<T, RPS>(result, y + pos, simd_lid);
    }
"""

# Compute membership within each simdgroup to remove the dependent map
# launch. Repeating this vote for every output tile has a measurable cost.
VOTE = r"""
    const uint same = simd_sum((rhs[simd_lid] == rhs[index]) ? (1u << simd_lid) : 0u);
    uint mask = ctz(same) == index ? same : 0u;
"""
PAIR_VOTE = r"""
    const uint same = simd_sum((rhs[simd_lid] == rhs[index]) ? (1u << simd_lid) : 0u);
    const uint before = popcount(same & ((1u << index) - 1u));
    if (before & 1u) return;
    const uint rest = same & (0xffffffffu << index) & ~(1u << index);
    const uint mask = (1u << index) | (rest & (0u - rest));
"""

MODES = {
    "sorted": (1, 2),
    "pair": (2, 2),
    "group": (4, 2),
    "narrow": (4, 1),
    "tile": (1, 2),
    "vote2": (2, 2),
    "vote4": (4, 2),
    "vote4x1": (4, 1),
}
INLINE = {1: "const uint mask = 1u << index;", 2: PAIR_VOTE, 4: VOTE}
MAPPED = ("sorted", "pair", "group", "narrow")


def expected_masks(ids, limit):
    """Independent CPU oracle for the GPU map, never used to schedule work."""
    if (
        limit not in (1, 2, 4)
        or len(ids) != 4
        or any(len(row) != 8 or len(set(row)) != 8 for row in ids)
    ):
        raise ValueError("Expected four rows with eight distinct experts each")
    places = {}
    for j, expert in enumerate(v for row in ids for v in row):
        if type(expert) is not int or not 0 <= expert < 256:
            raise ValueError("Invalid expert index")
        places.setdefault(expert, []).append(j)
    if limit == 1:
        return [1 << slot for i in sorted(places) for slot in places[i]]
    result = [0] * 32
    for positions in places.values():
        for j in range(0, len(positions), limit):
            part = positions[j : j + limit]
            result[part[0]] = sum(1 << slot for slot in part)
    return result


@cache
def mapper():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="lab_expert_slots",
        input_names=["ids"],
        output_names=["leaders"],
        source=MAP,
    )


def gpu_map(ids, limit):
    import mlx.core as mx

    if ids.shape != (4, 8) or ids.dtype != mx.uint32 or limit not in (1, 2, 4):
        raise ValueError("Unsupported mapping inputs")
    return mapper()(
        inputs=[ids],
        template=[("LIMIT", limit)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(32,)],
        output_dtypes=[mx.uint32],
    )[0]


@cache
def kernel(limit, inline):
    import mlx.core as mx
    from omlx.patches import qwen35_moe_routed_decode as m

    rt, st, gt = formats(m)
    header = m._COMMON + m._format_header("rt", rt)
    header += m._format_header("st", st) + m._format_header("gt", gt)
    # Overload the installed dot helper for thread-private packed bytes.
    # Require the exact pinned interface and keep its arithmetic intact.
    signature = "inline float qdot_n("
    dot = header[header.index(signature) :]
    dot = dot[: dot.index("\n}") + 2]
    ptr = "const device uint8_t* w"
    if dot.count(ptr) != 1:
        raise RuntimeError("Unsupported packed dot interface")
    header += (
        "\nnamespace rt {\n"
        + dot.replace("const device ", "const thread ")
        + "\n}\n"
        + GROUP
    )
    source = m._GATE_UP_WINDOW_HEAD + m._GATE_UP_SHARED + ROUTED
    names = "x w scales biases rhs sg_w sg_s sg_b su_w su_s su_b g_w g_s g_b".split()
    if inline:
        source = source.replace("const uint mask = leaders[index];", INLINE[limit])
    else:
        names.append("leaders")
    for n in range(2, limit + 1):
        source += f"""
        else if (count == {n}) {{
            grouped_q6<{n}, RPS, T>(x, packed_w, scales, biases, y,
                                    mask, key, start, simd_lid);
        }}
        """
    return mx.fast.metal_kernel(
        name=f"lab_q6_reuse_{limit}_{int(inline)}",
        input_names=names,
        output_names=["y"],
        source=source,
        header=header,
    )


def formats(m):
    return m._Format(6, 64, True), m._Format(8, 128, True), m._Format(8, 64, True)


class Layer:
    """Bind complete arrays and reject unsupported layouts before dispatch."""

    def __init__(self, block, plan):
        from omlx.patches import qwen35_moe_routed_decode as m

        self.plan = plan
        layer = block["switch_mlp"]["gate_up_proj"]
        shared = m._shared_formats(block, 2048, plan.dtype)
        if (
            not shared
            or shared[0] != 512
            or (m._mlx_format(layer, 2048, 1024), shared[1], shared[3]) != formats(m)
            or layer["weight"].shape != (256, 1024, 384)
            or any(layer[k].shape != (256, 1024, 32) for k in ("scales", "biases"))
            or plan.gate_up_output != (4609,)
            or plan.top_k != 8
            or not plan.fold
            or plan.hidden != 2048
        ):
            raise RuntimeError("Wrong affine verifier layout")
        self.weights = [layer[k] for k in ("weight", "scales", "biases")]
        self.templates = {}
        for r in (1, 2):
            self.templates[r] = list(
                dict(plan.gate_up_template, RPS=r, NSG=4 // r, M=4).items()
            )

    def verify_bindings(self):
        """Require the native plan to bind the same full, contiguous storage.

        Keep strong references to every complete array throughout dispatch.
        Reject a different offset, layout, shape or copy even for one operand.
        """
        from omlx.patches import qwen35_moe_routed_decode as m

        for full, view in zip(self.weights, self.plan.gate_up_operands, strict=True):
            if (
                full.dtype != view.dtype
                or view.shape != (1, *full.shape[1:])
                or not memoryview(full).c_contiguous
                or not memoryview(view).c_contiguous
                or m._address(full) != m._address(view)
            ):
                raise RuntimeError("Different native expert storage")
        self.bound = self.plan.gate_up_operands

    def gate(self, x, ids, mode, mapping=None):
        plan = self.plan
        if x.shape != (4, 2048) or x.dtype != plan.dtype:
            raise RuntimeError("Wrong verifier activations")
        if mode in ("stock", "whole"):
            launch = plan.window_gate_up_kernel
            weights = self.weights if mode == "whole" else plan.gate_up_operands
            operands = [x, *weights, ids, *plan.shared_gate_up_operands]
            rows = 2
        else:
            weights = self.weights
            if mode.endswith("-bound"):
                weights = self.bound
                mode = mode.removesuffix("-bound")
            limit, rows = MODES[mode]
            inline = mode not in MAPPED
            launch = kernel(limit, inline)
            operands = [x, *weights, ids, *plan.shared_gate_up_operands]
            if not inline:
                operands.append(gpu_map(ids, limit) if mapping is None else mapping)
        return launch(
            inputs=operands,
            template=self.templates[rows],
            grid=(32, (4 // rows) * (4 * (1 + 512 // 4) + 32 * (512 // 4)), 1),
            threadgroup=(32, 4 // rows, 1),
            output_shapes=[(4, 4609)],
            output_dtypes=[plan.dtype],
        )[0]
