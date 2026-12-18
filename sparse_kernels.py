"""Batch independent mask and attention launches for the pinned M3 verifier."""

import ast
from functools import lru_cache
import hashlib
from pathlib import Path

LANGUAGE = "807444cee2c2e0fa217640b661d90abfe8aa6304a5f628a2ed51ecfbdb30fe7a"
FAST = "5e2fbf0034a6712f8152a15215fbaae4ca41df7adf64a0c3d163a5ecf1d34a7a"


def checked(module, digest):
    raw = Path(module.__file__).with_suffix(".py").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError("Unknown QSA source, refusing to patch")
    return raw.decode()


def adapt(q, core, dispatch):
    """Keep the installed prologue, cache writes, gate and output projection."""
    checked(core, FAST)
    module = ast.parse(checked(q, LANGUAGE))
    (cls,) = [
        n
        for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == "Qwen4ExpAttention"
    ]
    (method,) = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_row_exact_masked_verify"
    ]
    (i,) = [i for i, n in enumerate(method.body) if isinstance(n, ast.For)]
    replacement = ast.parse(
        "outputs = lab_rows(indexer, index_queries, pooled_keys, queries, keys, values, self.scale)"
    ).body
    method.body[i : i + 1] = replacement
    # Compile only the checked installed method. Neither text nor generated
    # tokens from the model enter the code or the Metal program.
    namespace = dict(vars(q), lab_rows=dispatch)
    tree = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    exec(compile(tree, "<isolated-qsa>", "exec"), namespace)
    return namespace[method.name]


def replace_one(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError("Unexpected kernel layout")
    return s.replace(old, new)


def layout(first, rows):
    if rows not in (4, 8) or not 2052 <= first <= 131072 - rows + 1:
        raise ValueError("Unsupported QSA window")
    maximum = (first + rows - 1) // 4
    return 1 << ((maximum - 1) // 1024).bit_length()


MASK_OFFSETS = """
    const uint row = threadgroup_position_in_grid.y;
    const uint pitch = bank_shape[2];
    const uint start = pitch - ROWS + 1;
    const uint n = (start + row) / 4;
    const uint TAIL = (start + row) % 4;
    uint row_shift = 0;
    for (uint r = 0; r < row; ++r) row_shift += H * ((start + r) / 4);
    if (thread_position_in_threadgroup.x < ROWS - 1 - row)
        mask[row*pitch + start + row + thread_position_in_threadgroup.x] = false;
"""


@lru_cache(maxsize=1)
def selection_kernel(core):
    import mlx.core as mx

    source = core._DECODE_SELECT_SOURCE
    source = replace_one(
        source,
        "const uint n = uint(head_scores_shape[head_scores_ndim - 1]);",
        MASK_OFFSETS,
    )
    source = replace_one(
        source,
        "qsa_decode_block_score(head_scores,",
        "qsa_decode_block_score(head_scores + row_shift,",
    )
    source += core._DECODE_SELECT_MASK_EPILOGUE.replace("mask[", "mask[row*pitch + ")
    return mx.fast.metal_kernel(
        name="lab_qsa_select_rows",
        input_names=["head_scores", "divisor", "bank"],
        output_names=["mask"],
        source=source,
        header=core._DECODE_SELECT_HEADER,
        ensure_row_contiguous=False,
    )


def packed_mask(core, scores, keys):
    import mlx.core as mx

    rows = len(scores)
    end = keys.shape[2]
    per = layout(end - rows + 1, rows)
    flat = mx.concatenate([x.reshape(-1) for x in scores])
    return selection_kernel(core)(
        inputs=[flat, core._DECODE_SELECT_DIVISORS[128], keys],
        template=[("H", 4), ("K", 512), ("R", 4), ("ROWS", rows), ("PER", per)],
        grid=(1024, rows, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(rows, 1, 1, end)],
        output_dtypes=[mx.bool_],
    )[0]


# Each SIMD group visits the union of two rows' masks. The per-row recurrence
# still sees the original ordered subsequence, including its own partial tail.
SHARE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint part = threadgroup_position_in_grid.z % BLOCKS;
    const uint first = (threadgroup_position_in_grid.z / BLOCKS) * 2;
    const uint kv = threadgroup_position_in_grid.x;
    const uint h = kv * threads_per_threadgroup.y + thread_position_in_threadgroup.y;
    const uint n = keys_shape[2];
    float q[2][8], v[2][8] = {};
    float m[2] = {Limits<float>::finite_min,Limits<float>::finite_min};
    float z[2] = {};
    for (uint r=0;r<2;++r)
        for (uint d=0;d<8;++d)
            q[r][d] = scale[0] * queries[h * queries_strides[1] +
                (first+r) * queries_strides[2] + (lane*8+d)*queries_strides[3]];
    for (uint base=part;base<n;base+=32*BLOCKS) {
        uint p=base + lane*BLOCKS;
        ulong a=ulong(simd_ballot(p<n && mask[first*n+p]));
        ulong b=ulong(simd_ballot(p<n && mask[(first+1)*n+p]));
        ulong bits=a | b;
        while (bits) {
            uint pos=ctz(bits);
            bits &= bits-1;
            uint t=base+pos*BLOCKS;
            float k[8], value[8];
            for(uint d=0;d<8;++d) {
                k[d] = keys[kv*keys_strides[1]+t*keys_strides[2]+(lane*8+d)*keys_strides[3]];
                value[d] = values[kv*values_strides[1]+t*values_strides[2]+(lane*8+d)*values_strides[3]];
            }
            #pragma unroll
            for(uint r=0;r<2;++r) {
                if (((r==0?a:b)>>pos)&1ul) {
                    float dot=0;
                    for(uint d=0;d<8;++d) dot+=q[r][d]*k[d];
                    dot=simd_sum(dot);
                    float next=max(m[r],dot);
                    float decay=fast::exp(m[r]-next);
                    float weight=fast::exp(dot-next);
                    m[r]=next;
                    z[r]=z[r]*decay+weight;
                    for(uint d=0;d<8;++d) v[r][d]=v[r][d]*decay+weight*value[d];
                }
            }
        }
    }
    for(uint r=0;r<2;++r) {
        uint i=((first+r)*queries_shape[1]+h)*BLOCKS+part;
        if (lane==0) { sums[i]=z[r]; maxs[i]=m[r]; }
        for(uint d=0;d<8;++d) partials[i*256+lane*8+d]=T(v[r][d]);
    }
"""


@lru_cache(maxsize=2)
def read_kernel(core, paired):
    import mlx.core as mx

    if paired:
        source = SHARE
    else:
        source = core._DECODE_SDPA_PASS1_SOURCE
        for before, after in (
            (
                "const int block_idx = threadgroup_position_in_grid.z;",
                "const int block_idx = threadgroup_position_in_grid.z % BLOCKS; const int row = threadgroup_position_in_grid.z / BLOCKS;",
            ),
            ("int(keys_shape[2]);", "int(keys_shape[2]) - ROWS + row + 1;"),
            (
                "q_head_idx * queries_strides[1]",
                "row * queries_strides[2] + q_head_idx * queries_strides[1]",
            ),
            ("mask[(", "mask[row * mask_strides[0] + ("),
            (
                "o_offset = q_head_idx;",
                "o_offset = row * queries_shape[1] + q_head_idx;",
            ),
        ):
            source = replace_one(source, before, after)
    return mx.fast.metal_kernel(
        name="lab_qsa_pair" if paired else "lab_qsa_rows",
        input_names=["queries", "keys", "values", "mask", "scale"],
        output_names=["partials", "sums", "maxs"],
        source=source,
        ensure_row_contiguous=False,
    )


def packed_attention(core, query, key, value, mask, scale, paired):
    import mlx.core as mx

    _, heads, rows, d = query.shape
    n = key.shape[2]
    groups = heads // 2
    blocks = core._two_pass_blocks(groups, n)
    if (
        blocks is None
        or blocks != core._two_pass_blocks(groups, n - rows + 1)
        or rows not in (4, 8)
        or d != 256
        or heads not in (16, 24)
        or key.shape != (1, 2, n, 256)
        or value.shape != key.shape
        or mask.shape != (rows, 1, 1, n)
        or mask.dtype != mx.bool_
        or key.dtype != query.dtype
        or value.dtype != key.dtype
    ):
        raise RuntimeError("Unverified sparse read layout")
    dtype = query.dtype
    count = rows * heads
    partials = read_kernel(core, paired)(
        inputs=[query, key, value, mask, core._DECODE_SDPA_SCALES[scale]],
        template=[
            ("T", dtype),
            ("D", 256),
            ("V", 256),
            ("BLOCKS", blocks),
            ("ROWS", rows),
        ],
        grid=(64, groups, blocks * (rows // 2 if paired else rows)),
        threadgroup=(32, groups, 1),
        output_shapes=[(count, blocks, d), (count, blocks), (count, blocks)],
        output_dtypes=[dtype, mx.float32, mx.float32],
    )
    output = core._DECODE_SDPA_KERNELS[1](
        inputs=partials,
        template=[("T", dtype), ("D", d), ("BLOCKS", blocks)],
        grid=(count * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(1, rows, heads, d)],
        output_dtypes=[dtype],
    )[0]
    return output.transpose(0, 2, 1, 3)
