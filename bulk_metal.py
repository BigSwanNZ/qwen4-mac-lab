"""No-staging recurrent kernel and row indirection for disposable prefill replays."""

from functools import lru_cache

# Four independent value channels per SIMD group. All lanes read their own
# fragment straight from device memory. No local arrays shared among lanes.
DIRECT = r"""
    const uint row = thread_position_in_grid.x >> 3;
    const uint lane = thread_position_in_grid.x & 7;
    const uint h = row >> 7;
    const uint off = (h >> 1) * 32 + lane;
    const uint base = row * 32 + lane;
    const device float4 *prev = (const device float4 *) prior;
    device float4 *finals = (device float4 *) saved;
    const device vec<T,4> *keys = (const device vec<T,4> *) kk;
    const device vec<T,4> *queries = (const device vec<T,4> *) qq;
    float4 mem[4];
    for (uint j=0; j<4; ++j) mem[j] = prev[base+j*8];
    #pragma clang loop unroll_count(4)
    for (uint t=0; t<length; ++t) {
        const uint key = t*512 + off;
        const uint val = t*4096 + row;
        const uint gate = t*32 + h;
        float4 kv[4], qv[4];
        const float decay = forget[gate], rate = gain[gate], value = float(vv[val]);
        for (uint j=0; j<4; ++j) {
            kv[j] = float4(keys[key+j*8]);
            qv[j] = float4(queries[key+j*8]);
        }
        float2 pair = 0;
        for (uint j=0; j<4; ++j) {
            mem[j] *= decay;
            pair = fma(mem[j].xy,kv[j].xy,pair);
            pair = fma(mem[j].zw,kv[j].zw,pair);
        }
        float pred = pair.x + pair.y;
        for (ushort shift=4; shift>0; shift>>=1)
            pred += simd_shuffle_xor(pred,shift);
        const float change = (value - pred) * rate;
        float2 readout = 0;
        for (uint j=0; j<4; ++j) {
            mem[j] = fma(kv[j],float4(change),mem[j]);
            readout = fma(mem[j].xy,qv[j].xy,readout);
            readout = fma(mem[j].zw,qv[j].zw,readout);
        }
        float result = readout.x + readout.y;
        for (ushort shift=4; shift>0; shift>>=1)
            result += simd_shuffle_xor(result,shift);
        if (lane == 0) values[val] = T(result);
    }
    for (uint j=0; j<4; ++j) finals[base+j*8] = mem[j];
"""


@lru_cache(None)
def kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="lab_gdn_no_staging",
        input_names=["qq", "kk", "vv", "forget", "gain", "prior", "length"],
        output_names=["values", "saved"],
        source=DIRECT,
    )


def direct(q, k, v, a, b, log, bias, *, state, use_kernel):
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta

    rows = q.shape[1]
    shape = (1, 32, 128, 128)
    if not (
        use_kernel
        and 1024 <= rows <= 4096
        and q.shape == k.shape == (1, rows, 16, 128)
        and v.shape == (1, rows, 32, 128)
        and q.dtype == k.dtype == v.dtype == mx.bfloat16
        and a.shape == b.shape == (1, rows, 32)
        and log.shape == bias.shape == (32,)
        and (state is None or (state.dtype == mx.float32 and state.shape == shape))
    ):
        raise ValueError("Unsupported recurrence")
    decay, rate = _compute_g_beta(log, a, b, bias)
    if decay.shape != a.shape or rate.shape != b.shape:
        raise ValueError("Unexpected gates")
    prior = mx.zeros(shape, dtype=mx.float32) if state is None else state
    return kernel()(
        inputs=[
            q,
            k,
            v,
            decay.astype(mx.float32),
            rate.astype(mx.float32),
            prior,
            rows,
        ],
        template=[("T", q.dtype)],
        grid=(32768, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[v.shape, shape],
        output_dtypes=[v.dtype, mx.float32],
    )


def indirect(proj, tokens, rows, experts):
    import mlx.core as mx

    # Expert ids are sorted, token ids are not. Don't promise both are sorted.
    return mx.gather_qmm(
        tokens,
        proj.weight,
        proj.scales,
        proj.biases,
        lhs_indices=rows,
        rhs_indices=experts,
        group_size=proj.group_size,
        bits=proj.bits,
        mode=proj.mode,
    )


def stacked(block):
    """Read-only, process-local row concatenation of four input matrices."""
    import mlx.core as mx

    projections = [block.in_proj_qkv, block.in_proj_z, block.in_proj_b, block.in_proj_a]
    if any(
        not (
            layer.bits == 8
            and layer.group_size == 64
            and layer.mode == "affine"
            and "bias" not in layer
            and layer.weight.shape == (rows, 512)
            and layer.scales.shape == layer.biases.shape == (rows, 32)
            and layer.scales.dtype == layer.biases.dtype == mx.bfloat16
        )
        for layer, rows in zip(projections, (8192, 4096, 32, 32), strict=True)
    ):
        raise RuntimeError("Unexpected GDN input formats")
    weights, scales, biases = [
        mx.concatenate([layer[key] for layer in projections], axis=0)
        for key in ("weight", "scales", "biases")
    ]
    dense = mx.dequantize(weights, scales, biases, group_size=64, bits=8)
    if dense.dtype != mx.bfloat16:
        raise RuntimeError("Unexpected materialized dtype")
    mx.eval(weights, scales, biases, dense)

    def split(result):
        # The subsequent fused prework and norm kernels require contiguous rows.
        return [
            mx.contiguous(v) for v in mx.split(result, [8192, 12288, 12320], axis=-1)
        ]

    def packed(x):
        return split(
            mx.quantized_matmul(x, weights, scales, biases, group_size=64, bits=8)
        )

    def materialized(x):
        return split(x @ dense.T)

    return packed, materialized
