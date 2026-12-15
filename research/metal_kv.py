"""Standalone rk4v4-style MLX/Metal experiment for Apple silicon.

Run with an MLX Python environment: python3 metal_kv.py
Tested with MLX 0.32.5. Uses only synthetic, deterministic data and writes
nothing by default. stdout is JSON. No connection to a running model.
One step of dense, unmasked grouped-query attention. Input values must be
finite and scales representable in FP16. No sparse routing or cache manager.
The two output paths read the same custom 4-bit storage layout. This format
is lossy. CPU checks compare decoded bytes, not accuracy of generated text.
Public reference (binary compatibility with NInfer has not been tested):
https://github.com/1314521gjy/engine-tuning-kit/blob/cc047e39b728a64bf34ce37511dff3eaa5186a4f/skills/rk4v4-kv-quantization/references/codebook.md
"""

from __future__ import annotations
import argparse
import json
import statistics
import time
import mlx.core as mx
import numpy as np

D, KV, Q, RATIO = 256, 2, 16, 8
LEVELS = np.array(
    [0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326], np.float32
)
THRESH = np.array(
    [0.25825, 0.52245, 0.79960, 1.09930, 1.43715, 1.84355, 2.40080], np.float32
)
HEADER = """
inline uchar rk4_level(float a) {
    return uchar((a>0.25825f)+(a>0.52245f)+(a>0.79960f)+(a>1.09930f)
        +(a>1.43715f)+(a>1.84355f)+(a>2.40080f));
}
inline float decode_k(uchar u) {
    constexpr float lut[8] = {0.1284f,0.3881f,0.6568f,0.9424f,1.2562f,1.6181f,2.0690f,2.7326f};
    return (u & 8) ? -lut[u & 7] : lut[u & 7];
}
inline int decode_v(uchar u) { return int(u ^ 8) - 8; }
// Round 7*x/amax to nearest even. Exact comparisons avoid two divisions
// shifting halfway values to opposite sides of a rounding boundary.
inline int quant_v(float x,float peak) {
    if (peak==0.f) return 0;
    float a = abs(x)*14.f;
    int m=(a>peak)+(a>=peak*3.f)+(a>peak*5.f)+(a>=peak*7.f)
         +(a>peak*9.f)+(a>=peak*11.f)+(a>peak*13.f);
    return x<0 ? -m : m;
}
"""

# One SIMD group encodes 64 channels. Byte i packs channel i and i+32.
# K stores sign+magnitude, V stores two's complement. Scales use FP16.
PACK = mx.fast.metal_kernel(
    name="g64_k_g32_v_pack",
    input_names=["rot", "val"],
    output_names=["kc", "ks", "vc", "vs"],
    header=HEADER,
    source="""
    const uint t = thread_position_in_grid.x, g = t / 32, l = t % 32;
    const uint j = 64*g + l;
    float a = rot[j], b = rot[j+32];
    float rms = sqrt(simd_sum(a*a+b*b) * (1.0f/64.0f) + 1e-12f);
    uchar lo = rk4_level(abs(a)/rms) | (a < 0 ? 8 : 0);
    uchar hi = rk4_level(abs(b)/rms) | (b < 0 ? 8 : 0);
    float u = decode_k(lo), w = decode_k(hi);
    float ls = simd_sum(a*u+b*w) / simd_sum(u*u+w*w);
    kc[t] = lo | (hi << 4);
    float x = float(val[j]), y = float(val[j+32]);
    float px=simd_max(abs(x)), py=simd_max(abs(y));
    float sx=px/7.f, sy=py/7.f;
    int ix = quant_v(x,px);
    int iy = quant_v(y,py);
    vc[t] = uchar((ix & 15) | ((iy & 15) << 4));
    if (l == 0) {
        ks[g] = half(ls);
        vs[2*g] = half(sx);
        vs[2*g+1] = half(sy);
    }
""",
)
# Reading compressed K directly avoids materializing the full float K matrix.
SCORES = mx.fast.metal_kernel(
    name="kv4_grouped_scores",
    input_names=["rq", "kc", "ks"],
    output_names=["logits"],
    header=HEADER,
    source="""
    const uint t = thread_position_in_grid.x;
    const uint row = t/32, l = t%32, h = row/N, pos = row%N;
    float acc[8]={0};
    for (uint g=0; g<4; ++g) {
        uchar u = kc[row*128+32*g+l];
        float s = float(ks[row*4+g]);
        float k0 = decode_k(u & 15)*s, k1 = decode_k(u>>4)*s;
        for (uint r=0; r<8; ++r) {
            uint off = (8*h+r)*256+64*g+l;
            acc[r] += rq[off]*k0 + rq[off+32]*k1;
        }
    }
    for (uint r=0; r<8; ++r) {
        float score = simd_sum(acc[r]);
        if(l==0) logits[(8*h+r)*N+pos] = score*(1.f/16.f);
    }
""",
)
# Each thread accumulates two channels of V across a stripe of the sequence.
# The 8 query heads share each value read; partial results are reduced by MLX.
VALUES = mx.fast.metal_kernel(
    name="kv4_grouped_values",
    input_names=["prob", "vc", "vs"],
    output_names=["partial"],
    header=HEADER,
    source="""
    const uint t=thread_position_in_grid.x, part=t/128, l=t%128;
    const uint h=part/PARTS, which=part%PARTS, g=l/32;
    float2 sums[8]={};
    for(uint i=which*STRIPE;i<min(uint(N),(which+1)*STRIPE);++i) {
        uint row=h*N+i;
        uchar u=vc[128*row+l];
        float2 v=float2(float(decode_v(u & 15))*float(vs[8*row+2*g]),
                        float(decode_v(u >> 4))*float(vs[8*row+2*g+1]));
        for(uint r=0;r<8;++r) sums[r]+=prob[(8*h+r)*N+i]*v;
    }
    for(uint r=0;r<8;++r) {
        uint outidx=((h*8+r)*PARTS+which)*256+64*g+(l%32);
        partial[outidx]=sums[r].x;
        partial[outidx+32]=sums[r].y;
    }
""",
)


def encode(k, v):
    """Inputs are contiguous or strided BF16 arrays of shape [2,n,256]."""
    if (
        k.shape != v.shape
        or k.ndim != 3
        or k.shape[0] != KV
        or k.shape[2] != D
        or not 1 <= k.shape[1] <= 262144
    ):
        raise ValueError("Expected nonempty K,V with shape (2,n,256)")
    if k.dtype != mx.bfloat16 or v.dtype != mx.bfloat16:
        raise ValueError("K,V must be BF16")
    n = k.shape[1]
    return PACK(
        inputs=[mx.hadamard_transform(k.astype(mx.float32)), v],
        grid=(KV * n * 128, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(KV, n, d) for d in (128, 4, 128, 8)],
        output_dtypes=[mx.uint8, mx.float16, mx.uint8, mx.float16],
    )


def check_layout(q, packed, stripe):
    """One unmasked query per head. Pass only validated finite cache values."""
    if q.shape != (Q, D) or q.dtype != mx.bfloat16:
        raise ValueError("Expected BF16 Q with shape (16,256)")
    if type(stripe) is not int or not 1 <= stripe <= 512:
        raise ValueError("Expected a stripe length in 1..512")
    kc, ks, vc, vs = packed
    if kc.ndim != 3:
        raise ValueError("Incorrect cache rank")
    n = kc.shape[1]
    if (
        not 1 <= n <= 262144
        or [x.shape for x in packed] != [(KV, n, d) for d in (128, 4, 128, 8)]
        or ([x.dtype for x in packed] != [mx.uint8, mx.float16, mx.uint8, mx.float16])
    ):
        raise ValueError("Incorrect cache layout")
    return n


def attention(q, packed, stripe=64):
    n = check_layout(q, packed, stripe)
    kc, ks, vc, vs = packed
    rq = mx.hadamard_transform(q.astype(mx.float32))
    (logits,) = SCORES(
        inputs=[rq, kc, ks],
        grid=(KV * n * 32, 1, 1),
        threadgroup=(64, 1, 1),
        template=[("N", n)],
        output_shapes=[(Q, n)],
        output_dtypes=[mx.float32],
    )
    parts = (n + stripe - 1) // stripe
    (partial,) = VALUES(
        inputs=[mx.softmax(logits, axis=-1), vc, vs],
        grid=(KV * parts * 128, 1, 1),
        threadgroup=(128, 1, 1),
        template=[("N", n), ("PARTS", parts), ("STRIPE", stripe)],
        output_shapes=[(Q, parts, D)],
        output_dtypes=[mx.float32],
    )
    return partial.sum(axis=1)


# Split-KV attention. A SIMD group processes GROUP neighboring query heads
# at once. Keep each stripe's softmax numerator and normalizer in registers.
FUSED = mx.fast.metal_kernel(
    name="kv4_online_grouped",
    input_names=["rq", "kc", "ks", "vc", "vs"],
    output_names=["numer", "maxlog", "denom"],
    header=HEADER,
    source="""
    uint t=thread_position_in_grid.x, warp=t/32, l=t%32;
    uint part=(warp*GROUP)/16, head=(warp*GROUP)%16, h=head/8;
    float2 query[GROUP][4], acc[GROUP][4];
    float high[GROUP], total[GROUP];
    for(uint r=0;r<GROUP;r++) {
        high[r]=-INFINITY; total[r]=0.f;
        for(uint g=0;g<4;g++) {
            uint idx=256*(head+r)+64*g+l;
            query[r][g]=float2(rq[idx],rq[idx+32])*(1.f/16.f);
            acc[r][g]=float2(0.f);
        }
    }
    for(uint i=part*STRIPE;i<min(uint(N),(part+1)*STRIPE);++i) {
        uint row=h*N+i;
        float score[GROUP]={};
        float2 val[4];
        for(uint g=0;g<4;g++){
            uint offset=128*row+32*g+l;
            uchar key=kc[offset], z=vc[offset];
            float2 k=float2(decode_k(key&15),decode_k(key>>4))*float(ks[4*row+g]);
            for(uint r=0;r<GROUP;r++) score[r]+=dot(query[r][g],k);
            val[g]=float2(float(decode_v(z&15))*float(vs[8*row+2*g]),
                          float(decode_v(z>>4))*float(vs[8*row+2*g+1]));
        }
        for(uint r=0;r<GROUP;r++) {
            float a=simd_sum(score[r]);
            float newhigh=max(high[r],a);
            float w=metal::fast::exp(a-newhigh), shrink=metal::fast::exp(high[r]-newhigh);
            total[r]=total[r]*shrink+w;
            for(uint g=0;g<4;g++) acc[r][g]=acc[r][g]*shrink+val[g]*w;
            high[r]=newhigh;
        }
    }
    for(uint r=0;r<GROUP;r++){
        uint s=(head+r)*PARTS+part;
        if(!l){maxlog[s]=high[r];denom[s]=total[r];}
        for(uint g=0;g<4;++g){
            uint offset=s*256+64*g+l;
            numer[offset]=acc[r][g].x;
            numer[offset+32]=acc[r][g].y;
        }
    }
""",
)


def fused_attention(q, packed, stripe=128, group=2):
    """Same inputs as attention(). Compute a per-stripe streaming softmax."""
    n = check_layout(q, packed, stripe)
    if type(group) is not int or group not in (1, 2, 4, 8):
        raise ValueError("GROUP must divide the number of queries per KV head")
    parts = (n + stripe - 1) // stripe
    rq = mx.hadamard_transform(q.astype(mx.float32))
    num, hi, den = FUSED(
        inputs=[rq, *packed],
        grid=(Q // group * parts * 32, 1, 1),
        threadgroup=(64, 1, 1),
        template=[("N", n), ("PARTS", parts), ("STRIPE", stripe), ("GROUP", group)],
        output_shapes=[(Q, parts, D), (Q, parts, 1), (Q, parts, 1)],
        output_dtypes=[mx.float32] * 3,
    )
    w = mx.exp(hi - hi.max(axis=1, keepdims=True))
    return (num * w).sum(axis=1) / (den * w).sum(axis=1)


def native(q, k, v):
    return mx.fast.scaled_dot_product_attention(
        q[None, :, None, :], k[None], v[None], scale=1 / 16
    ).reshape(Q, D)


def sample(n, seed):
    mx.random.seed(seed)
    q, k, v = [
        mx.random.normal(t).astype(mx.bfloat16)
        for t in ((Q, D), (KV, n, D), (KV, n, D))
    ]
    mx.eval(q, k, v)
    return q, k, v


def as_float(x):
    return np.asarray(x.astype(mx.float32))


def rotate_cpu(x):
    """Independent Sylvester butterfly, using float64 in the reference."""
    y = x.astype(np.float64).copy()
    width = 1
    while width < D:
        z = y.reshape(-1, 2, width)
        left, right = z[:, 0].copy(), z[:, 1].copy()
        z[:, 0], z[:, 1] = left + right, left - right
        width *= 2
    return y / 16


def unpack_cpu(c):
    u = c.reshape(-1, 32)
    return np.concatenate([u & 15, u >> 4], axis=-1).reshape(KV, -1, D)


def reference(q, k, v, packed):
    kc, ks, vc, vs = [np.asarray(x) for x in packed]
    k0 = rotate_cpu(as_float(k)).reshape(-1, 64)
    z = k0 / np.sqrt((k0 * k0).mean(axis=1, keepdims=True) + 1e-12)
    code = np.searchsorted(THRESH, np.abs(z)) + (z < 0) * 8
    v0 = as_float(v).astype(np.float64).reshape(-1, 32)
    sv = np.abs(v0).max(axis=1, keepdims=True) / 7
    peak = np.abs(v0).max(axis=1, keepdims=True)
    vcode = (
        np.rint(7 * v0 / np.where(peak > 0, peak, 1)).clip(-7, 7).astype(np.int32) & 15
    )
    ck = unpack_cpu(kc).reshape(-1, 64)
    cv = unpack_cpu(vc).reshape(-1, 32)
    kdiff = int(np.count_nonzero(ck != code))
    vdiff = int(np.count_nonzero(cv != vcode))
    signed = LEVELS[ck & 7].astype(np.float64) * np.where(ck & 8, -1, 1)
    ls = (k0 * signed).sum(axis=1) / (signed * signed).sum(axis=1)
    for ref, actual in ((ls, ks), (sv, vs)):
        np.testing.assert_allclose(
            actual.reshape(-1), ref.reshape(-1), atol=6e-8, rtol=0.0006
        )
    # Compare the GPU read path to independent decoding of the actual bytes.
    keys = (signed * ks.reshape(-1, 1)).reshape(KV, -1, D)
    values = (((cv.astype(np.int32) ^ 8) - 8) * vs.reshape(-1, 1)).reshape(KV, -1, D)
    rq = rotate_cpu(as_float(q)).reshape(KV, RATIO, D)
    logit = (rq @ keys.transpose(0, 2, 1)) / 16
    w = np.exp(logit - logit.max(axis=-1, keepdims=True))
    out = ((w / w.sum(axis=-1, keepdims=True)) @ values).reshape(Q, D)
    return out, kdiff, vdiff


def validate():
    tests = []
    for name, n in [
        ("one", 1),
        ("tail", 65),
        ("random", 257),
        ("zeros", 7),
        ("outliers", 33),
        ("short", 31),
        ("halfway", 3),
        ("boundary", 128),
    ]:
        q, k, v = sample(n, 230 + n)
        if name == "zeros":
            k, v = mx.zeros_like(k), mx.zeros_like(v)
        if name == "halfway":
            v = mx.tile(
                mx.array(
                    [14, -14, 0, 1, 3, 5, 7, 9, 11, 13, -1, -3, -5, -7, -9, -11],
                    dtype=mx.bfloat16,
                ),
                (KV, n, D // 16),
            )
        if name == "outliers":
            k = mx.where(mx.arange(D) == 11, k * 20, k).astype(mx.bfloat16)
            v = mx.where(mx.arange(D) == 73, v * 15, v).astype(mx.bfloat16)
        cache = encode(k, v)
        repeat = encode(k, v)
        mx.eval(*cache, *repeat)
        assert all(
            np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(cache, repeat)
        )
        expect, kdiff, vdiff = reference(q, k, v, cache)
        a = as_float(attention(q, cache))
        b = as_float(attention(q, cache))
        assert kdiff == 0 and vdiff == 0, (name, kdiff, vdiff)
        assert np.isfinite(a).all() and np.array_equal(a, b)
        fused = as_float(fused_attention(q, cache))
        assert np.array_equal(fused, as_float(fused_attention(q, cache)))
        assert np.isfinite(fused).all()
        np.testing.assert_allclose(fused, expect, rtol=3e-5, atol=2e-5)
        np.testing.assert_allclose(a, expect, rtol=3e-5, atol=2e-5)
        assert sum(x.nbytes for x in cache) == n * KV * 280
        tests.append(
            dict(
                case=name,
                n=n,
                abs_max=float(np.abs(a - expect).max()),
                fused_abs_max=float(np.abs(fused - expect).max()),
                k_code_diff=kdiff,
                v_code_diff=vdiff,
                channels_per_tensor=n * KV * D,
            )
        )
    return tests


def relative(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return dict(
        relative_l2=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
        cosine=float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))),
    )


def timed(f, iters=1):
    mx.synchronize()
    start = time.perf_counter_ns()
    for _ in range(iters):
        result = f()
        if isinstance(result, (list, tuple)):
            mx.eval(*result)
        else:
            mx.eval(result)
    mx.synchronize()
    return (time.perf_counter_ns() - start) / (iters * 1e6)


def measure(n, rounds):
    q, k, v = sample(n, 42 + n)

    def pack():
        return encode(k, v)

    p = pack()
    mx.eval(*p)

    def baseline():
        return native(q, k, v)

    def separate():
        return attention(q, p).astype(mx.bfloat16)

    def fused():
        return fused_attention(q, p).astype(mx.bfloat16)

    ref = as_float(baseline())
    loss = {
        name: relative(as_float(fn()), ref)
        for name, fn in [("separate", separate), ("fused", fused)]
    }
    np.testing.assert_allclose(
        as_float(attention(q, p)), as_float(fused_attention(q, p)), rtol=3e-5, atol=2e-5
    )
    arms = [("native", baseline), ("separate", separate), ("fused", fused)]
    for fn in [pack, baseline, separate, fused] * 4:
        timed(fn)
    buf = {key: [] for key, _ in arms}
    buf["encode"] = []
    for i in range(rounds):
        # Rotate the starting position, mirror each pass to counter drift.
        order = arms[i % 3 :] + arms[: i % 3]
        for key, fn in order + order[::-1]:
            buf[key].append(timed(fn))
        buf["encode"].append(timed(pack))
    stats = {
        key: {
            "ms": statistics.median(x),
            "p10": float(np.percentile(x, 10)),
            "p90": float(np.percentile(x, 90)),
            "count": len(x),
        }
        for key, x in buf.items()
    }
    return dict(
        n=n,
        bf16_bytes=k.nbytes + v.nbytes,
        packed_bytes=sum(x.nbytes for x in p),
        timings=stats,
        quality=loss,
        fused_vs_native=stats["fused"]["ms"] / stats["native"]["ms"],
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all correctness checks")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", nargs="+", type=int, default=[4096, 32768, 131072])
    ap.add_argument("--rounds", type=int, default=24)
    args = ap.parse_args()
    if not all(1 <= n <= 262144 for n in args.sizes) or not 1 <= args.rounds <= 200:
        ap.error("sizes must be 1..262144 and rounds 1..200")
    if not mx.metal.is_available():
        raise RuntimeError("A Metal-enabled Mac with MLX is required")
    mx.set_default_device(mx.gpu)
    print(
        json.dumps(
            dict(
                device=mx.device_info()["device_name"],
                mlx=mx.__version__,
                checks=validate(),
                results=[measure(n, args.rounds) for n in args.sizes],
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
