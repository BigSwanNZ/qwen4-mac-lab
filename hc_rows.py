"""Four-row Q8 hyper-connection experiments for the pinned M3 Ultra worker."""

from contextlib import ExitStack, contextmanager
import random
from unittest.mock import patch

from joint_probe import equal

# Compile against the host's own dot and threadgroup operand helpers. Each SIMD
# group issues one weight fragment for several rows, then stages the 32 partials
# for each output in the original order. Keep sigmoid and the stream reduction.
UP = r"""
    constexpr int D = 256;
    constexpr int width = 2048;
    constexpr int groups = 4;
    constexpr int padded = 33;
    constexpr int tile = C / groups;
    constexpr int stride = 260;
    static_assert(C * M == 128, "expected 128 outputs per block");
    threadgroup T activated[D * M];
    threadgroup float scratch[C * M * padded];
    const int tid = int(thread_index_in_threadgroup);
    const int col0 = int(threadgroup_position_in_grid.y) * tile;
    const int row0 = int(threadgroup_position_in_grid.z) * M;
    const int lane = int(thread_index_in_simdgroup);
    const int warp = int(simdgroup_index_in_threadgroup);
    const int stream = tid % groups;
    const int row = row0 + tid / C;
    const int col = col0 + (tid % C) / groups;
    const int channel = stream * width + col;
    const float norm = tid < 128 ? float(base[row * 8192 + channel]) : 0.0f;

    for (int a = tid; a < M * D; a += 256) {
        const int k = (a / D + row0) * 4 * stride + a % D;
        float v = (split[k] + split[k+stride] + split[k+2*stride] + split[k+3*stride]) / 4.0f;
        activated[a] = T(v / (1.0f + metal::exp(-v)));
    }
    if (GATE && col0 == 0 && tid < M * groups) {
        const int r = row0 + tid / groups;
        int k = r * 4 * stride + D + stream;
        float v = (split[k] + split[k+stride] + split[k+2*stride] + split[k+3*stride]) / 4.0f;
        inject[r * groups + stream] = T(2.0f / (1.0f + metal::exp(-v)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vals[M][8];
    float sums[M];
    for (int r = 0; r < M; ++r) {
        sums[r] = hc_load_vector_tg<T, 8, 8>(activated + r*D + lane*8, vals[r]);
    }
    for (int j = warp; j < C; j += 8) {
        const int n = col0 + j % tile + (j / tile) * width;
        const device uint8_t* packed = ((const device uint8_t*)weights) + n * D + lane*8;
        const int g = n * 4 + lane / 8;
        const float factor = float(scales[g]);
        const float offset = float(biases[g]);
        for (int r = 0; r < M; ++r) {
            scratch[(r*C+j)*padded+lane] = hc_qdot<8,8>(packed,vals[r],factor,offset,sums[r]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        const int start = (tid/C*C + stream*tile + col-col0)*padded;
        float a = 0.0f;
        for (int j = 0; j < 32; ++j) a += scratch[start + j];
        float p = (1.0f / (1.0f + metal::exp(-a))) * norm;
        p += simd_shuffle_down(p, 1);
        p += simd_shuffle_down(p, 2);
        if (stream == 0) result[row*width+col] = T(p / 4.0f);
    }
"""

ARMS = (
    "native",
    "mirror",
    "down4",
    "wide",
    "wide4",
    "pair",
    "quad",
    "pair4",
    "quad4",
    "split2",
    "split4",
    "paired2",
    "paired4",
    "down_ready",
    "up_ready",
)
REPS = 8


def schedule(site):
    rng = random.Random(31841 + site)
    for _ in range(REPS // 2):
        seq = list(ARMS)
        rng.shuffle(seq)
        yield from seq
        yield from reversed(seq)


def eligible(mx, x, parts, rows, hc, hidden, rank, dtype, up):
    return (
        (rows, hc, hidden, rank) == (4, 4, 2048, 256)
        and dtype == mx.bfloat16
        and x.shape == (4, 8192)
        and x.dtype == dtype
        and parts.shape == (4, 4, 260)
        and parts.dtype == mx.float32
        and up.bits == 8
        and up.group_size == 64
        and up.mode == "affine"
        and up["weight"].shape == (8192, 64)
        and up["weight"].dtype == mx.uint32
        and all(
            up[key].shape == (8192, 4) and up[key].dtype == dtype
            for key in ("scales", "biases")
        )
    )


def project(h, mx, rows_per_group, x, parts, up, inject):
    if rows_per_group not in (2, 4):
        raise ValueError("Unsupported HC group size")
    cols = 128 // rows_per_group
    kernel = h._kernel(
        "lab_hc_shared_q8",
        ["base", "split", "weights", "scales", "biases"],
        ["result", "inject"],
        UP,
        header=h._V2_HEADER,
    )
    return kernel(
        inputs=[x, parts, up["weight"], up["scales"], up["biases"]],
        template=[
            ("T", mx.bfloat16),
            ("C", cols),
            ("M", rows_per_group),
            ("GATE", int(inject)),
        ],
        grid=(256, 8192 // cols, 4 // rows_per_group),
        threadgroup=(256, 1, 1),
        output_shapes=[(4, 2048), (4, 4)],
        output_dtypes=[mx.bfloat16] * 2,
    )


class Trial:
    def __init__(self, mx, bank, arm, proof):
        self.mx, self.bank, self.arm, self.proof = mx, bank, arm, proof
        self.tests = []
        self.counts = [0, 0]

    def stage(self, idx, deps, fn, used):
        i = self.counts[idx]
        self.counts[idx] += 1
        if self.arm == "capture":
            out = fn()
            self.bank[idx].append((deps, out))
            return out
        old, ref = self.bank[idx][i]
        if (idx == 0 and self.arm == "down_ready") or (
            idx == 1 and self.arm == "up_ready"
        ):
            ready = iter(self.mx.depends([x for x in ref if x is not None], deps))
            out = tuple(None if v is None else next(ready) for v in ref)
        else:
            out = fn()
        if self.proof:

            def same(a, b):
                # The final mixer has no injection gate. Its last four partials
                # are padding and are never populated or consumed.
                if i == 80 and a.shape == (4, 4, 260):
                    return equal(self.mx, a[:, :, :256], b[:, :, :256])
                return equal(self.mx, a, b)

            self.tests.extend(same(x, y) for x, y in zip(old, deps, strict=True))
            for j, (a, b) in enumerate(zip(ref, out, strict=True)):
                if a is None and b is None:
                    continue
                if j < used:
                    self.tests.append(same(a, b))
        return out

    def run_down(self, h, down, args):
        if self.arm.startswith(("split", "paired")):
            return split_down(h, self.mx, int(self.arm[-1]), *args)
        return down(*args)

    @contextmanager
    def install(self, g, q, head):
        if self.arm == "native":
            yield
            return
        h = q.hc_fused
        down, up = h._kernel_norm_down, h._kernel_up_mix
        rps, outputs = h._down_rps, h._up_outputs

        def first(*args):
            _, flat, operands, rows, *_ = args
            if rows != 4 or self.counts[0] >= 81:
                return down(*args)

            def run():
                return self.run_down(h, down, args)

            return self.stage(0, [flat, *(operands or ())], run, 3)

        def last(*args):
            x, parts, rows, _, _, _, _, weight, inject = args
            if rows != 4 or self.counts[1] >= 81:
                return up(*args)
            if inject != (self.counts[1] < 80) or not eligible(self.mx, *args[:-1]):
                raise RuntimeError("Unsupported HC layout")

            def run():
                if self.arm.startswith(("pair", "quad")):
                    return project(
                        h,
                        self.mx,
                        2 if self.arm.startswith("pair") else 4,
                        x,
                        parts,
                        weight,
                        inject,
                    )
                return up(*args)

            return self.stage(1, [x, parts], run, 1 + int(inject))

        with ExitStack() as restore:
            restore.enter_context(patch.object(h, "_kernel_norm_down", first))
            restore.enter_context(patch.object(h, "_kernel_up_mix", last))
            if self.arm in ("wide4", "pair4", "quad4", "down4"):
                restore.enter_context(
                    patch.object(h, "_down_rps", lambda n: 4 if n == 4 else rps(n))
                )
            if self.arm in ("wide", "wide4"):
                restore.enter_context(
                    patch.object(
                        h, "_up_outputs", lambda n: 128 if n == 4 else outputs(n)
                    )
                )
            yield
        if self.counts != [81, 81]:
            raise RuntimeError(f"Incomplete HC test {self.counts}")


# Compute the stream norm once. Each SIMD group then holds a block of eight
# packed weights while it evaluates several verification rows. Injection dots
# retain the shorter four-value steps of the host kernel.
DOWN = r"""
    const int lane = int(thread_index_in_simdgroup);
    const int stream = int(threadgroup_position_in_grid.z);
    const int panel = int(threadgroup_position_in_grid.y);
    const int start = int(threadgroup_position_in_grid.x) * M;
    const int neuron = panel * 4 + int(simdgroup_index_in_threadgroup);
    const int channel = stream * 2048;
    float total[M] = {};
    if (neuron < 256) {
        for (int p=0; p<2048; p+=256) {
            const int i = channel + p + 8 * lane;
            const int pos = neuron * 8192 + i;
            const float wscale = float(ds[pos / 64]);
            const float shift = float(db[pos / 64]);
            const device uint8_t* q = (const device uint8_t*)dw + pos;
            for (int r=0; r<M; ++r) {
                float v[8];
                float sum = hc_load_vector<T,8,8>(x + (start+r)*8192 + i,v);
                total[r] += hc_qdot<8,8>(q,v,wscale,shift,sum);
            }
        }
    } else if (GATE) {
        for (int p=0; p<2048; p+=128) {
            const int i = channel + p + 4 * lane;
            const int pos = (neuron-256) * 8192 + i;
            const float wscale = float(gs[pos / 64]);
            const float shift = float(gb[pos / 64]);
            const device uint8_t* q = (const device uint8_t*)gw + pos;
            for (int r=0; r<M; ++r) {
                float v[4];
                float sum = hc_load_vector<T,4,8>(x + (start+r)*8192 + i,v);
                total[r] += hc_qdot<4,8>(q,v,wscale,shift,sum);
            }
        }
    }
    for (int r=0; r<M; ++r) {
        const float val = simd_sum(total[r]);
        if (lane==0) sums[((start+r)*4 + stream)*260+neuron] = val;
    }
"""


def split_down(
    h, mx, m, module, flat, write, rows, hc, hidden, rank, dtype, down, gate
):
    if (
        m not in (2, 4)
        or (rows, hc, hidden, rank) != (4, 4, 2048, 256)
        or dtype != mx.bfloat16
        or flat.shape != (4, 8192)
        or flat.dtype != dtype
        or down is None
    ):
        raise RuntimeError("Unsupported down group or stream layout")
    if write is None:
        residual = None
        x = h._kernel_norm(module, flat, rows, hc, hidden, dtype)
    else:
        residual, x = h._kernel_write_norm(
            module, flat, *write, rows, hc, hidden, dtype, precise=False
        )
    operands = []
    for layer, n in ((down, 256), (gate, 4)):
        if layer is None:
            operands.extend(operands[:3])
            continue
        if (
            layer.bits != 8
            or layer.group_size != 64
            or layer.mode != "affine"
            or layer["weight"].shape != (n, 2048)
            or layer["weight"].dtype != mx.uint32
            or any(
                layer[k].shape != (n, 128) or layer[k].dtype != dtype
                for k in ("scales", "biases")
            )
        ):
            raise RuntimeError("Unexpected down layout")
        operands.extend(layer[k] for k in ("weight", "scales", "biases"))
    kernel = h._kernel(
        "lab_hc_down_q8",
        ["x", "dw", "ds", "db", "gw", "gs", "gb"],
        ["sums"],
        DOWN,
        header=h._V2_HEADER,
    )
    parts = kernel(
        inputs=[x, *operands],
        template=[("T", dtype), ("M", m), ("GATE", int(gate is not None))],
        grid=(128 * (4 // m), 65, 4),
        threadgroup=(128, 1, 1),
        output_shapes=[(4, 4, 260)],
        output_dtypes=[mx.float32],
    )[0]
    return residual, x, parts
