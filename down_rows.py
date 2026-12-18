"""Reuse routed Q6 down weights across rows with the original shared reduction."""

from contextlib import contextmanager, ExitStack
from functools import cache
from random import Random
from unittest.mock import patch

from expert_reuse import Layer, formats
from joint_probe import equal

ARMS = (
    "native",
    "mirror",
    "layout",
    "two",
    "four",
    "joint",
    "both",
    "separate",
    "split",
)
PREFIXES = ("two", "four", "joint", "both", "split")
REPS = 8


def schedule(site):
    rng = Random(46382 + site)
    for _ in range(REPS // 2):
        order = list(ARMS)
        rng.shuffle(order)
        yield from order
        yield from reversed(order)


# Each output tile spans either two or four complete mixtures. Among the 16
# routed SIMD groups only a slot with no earlier equal ID issues the dots.
# The second pass in a four-row tile handles any leaders in slots 16..31.
# Use the same packed dot, accumulation, BF16 rounding and final combine.
DOWN = r"""
template<int C,int R,typename T>
METAL_FUNC void project_down(const device T* hidden, const device uchar* codes,
    const device T* scale, const device T* offset, threadgroup T* tiles,
    uint mask, uint expert, uint column, uint lane) {
    uint pos[C];
    for (int j=0;j<C;++j){
        uint i=ctz(mask);
        mask &= mask-1u;
        pos[j]=(i>>3)*9+(i&7);
    }
    float acc[C][R]={};
    for (uint k=0;k<512;k+=256) {
        float xs[C][8], sums[C];
        for (int j=0;j<C;++j) {
            const uint idx=pos[j]*512+pos[j]/9+k+lane*8;
            sums[j]=rd::load_vector<T>(hidden+idx,xs[j]);
        }
        for(int n=0;n<R;++n) {
            const uint cell=(expert*2048+column+n)*512+k+lane*8;
            const uint addr=(cell>>3)*6;
            uchar frag[6];
            for (int i=0;i<6;++i) frag[i]=codes[addr+i];
            float factor=float(scale[cell>>6]), bias=float(offset[cell>>6]);
            for(int j=0;j<C;++j)
                acc[j][n]+=rd::qdot_n(frag,xs[j],factor,bias,sums[j],8);
        }
    }
    for(int j=0;j<C;++j)
        for(int n=0;n<R;++n) {
            float z=simd_sum(acc[j][n]);
            if(lane==0) tiles[pos[j]*R+n]=T(z);
        }
}
"""

BODY = r"""
    static_assert(N==2048 && K==512 && KS==512 && TOPK==8 && NPART==9, "invalid shape");
    constexpr uint stride=9*512+1;
    const uint warp=simdgroup_index_in_threadgroup;
    const uint laneid=thread_index_in_simdgroup;
    const uint row0=threadgroup_position_in_grid.z*ROWS;
    const uint out_row=threadgroup_position_in_grid.y*RPS;
    const device T* features=hidden+row0*stride;
    const device uint* choice=ids+row0*8;
    const device uchar* bits=(const device uchar*)weight;
    threadgroup T tiles[ROWS*NPART*RPS];
    if (warp>=16) {
        uint r=warp-16;
        float v[RPS];
        const device uchar* pack=(const device uchar*)shared;
        sd::qmv_rows<T,KS,RPS,0>(pack,ss,sb,out_row,pack,ss,sb,out_row,
            features+r*stride+8*512,laneid,v);
        if(laneid==0)
            for(int j=0;j<RPS;++j) tiles[(r*9+8)*RPS+j]=T(v[j]);
    } else {
        for(uint i=warp;i<ROWS*8;i+=16) {
            uint expert=choice[i];
            uint mask=1u<<i;
            if(SHARE) {
                uint selected=(laneid<ROWS*8 && choice[laneid]==expert) ? (1u<<laneid) : 0u;
                mask=simd_sum(selected);
            }
            if(ctz(mask)!=i) continue;
            uint hits=popcount(mask);
            if(hits==1) {
                float v[RPS];
                uint row=expert*N+out_row;
                rd::qmv_rows<T,K,RPS,0>(bits,scales,biases,row,bits,scales,biases,row,
                    features+(i>>3)*stride+(i&7)*512,laneid,v);
                if(laneid==0)
                    for(int j=0;j<RPS;++j) tiles[(i+(i>>3))*RPS+j]=T(v[j]);
            }
            // additional cases are generated for this group's maximum membership
            EXTRA_CASES
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<ROWS) {
        const uint simd_gid=0;
        const uint simd_lid=laneid;
        const device T* scores=probs+(row0+warp)*8;
        const device T* x=features+warp*stride;
        device T* y=result+(row0+warp)*N;
        threadgroup T* part=tiles+warp*NPART*RPS;
        REDUCE_MIXTURE
    }
"""


# A second organization separates projection from combination. Each SIMD
# group writes four disjoint output channels of every matching slot directly.
SPLIT = r"""
    constexpr uint stride=4609;
    const uint tid=thread_position_in_grid.y;
    const uint i=tid%36;
    const uint out_row=(tid/36)*RPS;
    const uint laneid=thread_index_in_simdgroup;
    const device T* features=hidden;
    const device uchar* bits=(const device uchar*)weight;
    if(i>=32) {
        uint r=i-32;
        float v[RPS];
        const device uchar* pack=(const device uchar*)shared;
        sd::qmv_rows<T,KS,RPS,0>(pack,ss,sb,out_row,pack,ss,sb,out_row,
            features+r*stride+4096,laneid,v);
        if(laneid==0)
            for(int j=0;j<RPS;++j) tiles[(r*9+8)*N+out_row+j]=T(v[j]);
        return;
    }
    uint expert=ids[i];
    uint mask=1u<<i;
    if(SHARE) mask=simd_sum((ids[laneid]==expert) ? (1u<<laneid) : 0u);
    if(ctz(mask)!=i) return;
    uint hits=popcount(mask);
    if(hits==1){
        float v[RPS];
        uint row=expert*N+out_row;
        rd::qmv_rows<T,K,RPS,0>(bits,scales,biases,row,bits,scales,biases,row,
            features+(i>>3)*stride+(i&7)*512,laneid,v);
        if(laneid==0)
            for(int j=0;j<RPS;++j) tiles[(i+(i>>3))*N+out_row+j]=T(v[j]);
    }
    EXTRA_CASES
"""

BLEND = r"""
    const uint idx=thread_position_in_grid.x;
    const uint r=idx/N;
    const int out_row=idx%N;
    const device T* x=hidden+4609*r;
    const device T* scores=probs+r*TOPK;
    device T* y=result+r*N;
    const uint simd_lid=0;
    const uint simd_gid=0;
    T part[9];
    for(int s=0;s<9;++s) part[s]=tiles[(r*9+s)*N+out_row];
    REDUCE_MIXTURE
"""


@cache
def build(rows, share, split=False):
    if rows not in (2, 4):
        raise ValueError("Unsupported row group")
    import mlx.core as mx
    from omlx.patches import qwen35_moe_routed_decode as m

    rt, sd, _ = formats(m)
    header = m._COMMON + m._format_header("rd", rt) + m._format_header("sd", sd)
    # Bind the installed arithmetic, including its exact reduction order.
    begin = header.index("inline float qdot_n(")
    dot = header[begin : header.index("\n}", begin) + 2]
    if dot.count("const device uint8_t* w") != 1:
        raise RuntimeError("Incompatible Q6 operands")
    header += (
        "\nnamespace rd {\n"
        + dot.replace("const device ", "const thread ")
        + "\n}\n"
        + DOWN
    )
    marker = "if (simd_gid == 0 && int(simd_lid) < RPS)"
    end = m._DOWN_TAIL[m._DOWN_TAIL.index(marker) :]
    if end.count("GATE_VALUE") != 2 or end.count("SHARED_VALUE") != 1:
        raise RuntimeError("Unrecognized down reduction")
    end = end.replace("GATE_VALUE", "x[TOPK*K+KS]").replace(
        "SHARED_VALUE", "part[TOPK*RPS+int(simd_lid)]"
    )
    extra = (
        "".join(
            f"""else if(hits=={n})
                project_down<{n},RPS,T>(features,bits,scales,biases,tiles,mask,expert,out_row,laneid);
        """
            for n in range(2, rows + 1)
        )
        if share
        else ""
    )
    if split:
        if rows != 4:
            raise ValueError("Four rows required for split reduction")
        header = header.replace("threadgroup T* tiles", "device T* tiles").replace(
            "tiles[pos[j]*R+n]", "tiles[pos[j]*2048+column+n]"
        )
        return (
            mx.fast.metal_kernel(
                name=f"lab_down_scatter_{int(share)}",
                input_names="hidden weight scales biases shared ss sb ids".split(),
                output_names=["tiles"],
                source=SPLIT.replace("EXTRA_CASES", extra),
                header=header,
            ),
            mx.fast.metal_kernel(
                name="lab_down_reduce",
                input_names=["tiles", "hidden", "probs"],
                output_names=["result"],
                source=BLEND.replace("REDUCE_MIXTURE", end),
                header=m._COMMON,
            ),
        )
    return mx.fast.metal_kernel(
        name=f"lab_down_shared_{rows}_{int(share)}",
        input_names="hidden weight scales biases shared ss sb ids probs".split(),
        output_names=["result"],
        source=BODY.replace("EXTRA_CASES", extra).replace("REDUCE_MIXTURE", end),
        header=header,
    )


class Block(Layer):
    def __init__(self, block, plan):
        import mlx.core as mx
        from omlx.patches import qwen35_moe_routed_decode as m

        super().__init__(block, plan)
        self.verify_bindings()
        layer = block.switch_mlp.down_proj
        shared = m._shared_formats(block, 2048, plan.dtype)
        self.down = [layer[k] for k in ("weight", "scales", "biases")]
        if (
            plan.dtype != mx.bfloat16
            or layer.weight.shape != (256, 2048, 96)
            or layer.scales.shape != layer.biases.shape
            or layer.scales.shape != (256, 2048, 8)
            or m._mlx_format(layer, 512, 2048) != formats(m)[0]
            or shared[2] != formats(m)[1]
        ):
            raise RuntimeError("Invalid down format")
        for full, view in zip(self.down, plan.down_operands, strict=True):
            if (
                full.dtype != view.dtype
                or view.shape != (1, *full.shape[1:])
                or not memoryview(full).c_contiguous
                or not memoryview(view).c_contiguous
                or m._address(full) != m._address(view)
            ):
                raise RuntimeError("Unverified down binding")

    def reduce(self, h, ids, scores, mode):
        import mlx.core as mx

        if not (
            h.shape == (4, 4609)
            and ids.shape == scores.shape == (4, 8)
            and h.dtype == scores.dtype == mx.bfloat16
            and ids.dtype == mx.uint32
        ):
            raise RuntimeError(
                f"Wrong hidden layout {h.shape} {ids.shape} {scores.shape} {ids.dtype}"
            )
        rows = 2 if mode in ("two", "joint") else 4
        share = mode != "layout"
        p = self.plan
        if mode in ("separate", "split"):
            share = mode == "split"
            project, combine = build(4, share, True)
            raw = project(
                inputs=[h, *p.down_operands, *p.shared_down_operands, ids],
                template=p.down_template + [("RPS", 4), ("SHARE", int(share))],
                grid=(32, 36 * 512, 1),
                threadgroup=(32, 4, 1),
                output_shapes=[(36, 2048)],
                output_dtypes=[p.dtype],
            )[0]
            return combine(
                inputs=[raw, h, scores],
                template=p.down_template + [("RPS", 1)],
                grid=(8192, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(4, 2048)],
                output_dtypes=[p.dtype],
            )[0]
        return build(rows, share)(
            inputs=[h, *p.down_operands, *p.shared_down_operands, ids, scores],
            template=p.down_template
            + [("RPS", 4), ("ROWS", rows), ("SHARE", int(share))],
            grid=(32, (16 + rows) * 512, 4 // rows),
            threadgroup=(32, 16 + rows, 1),
            output_shapes=[(4, 2048)],
            output_dtypes=[p.dtype],
        )[0]


class Trial:
    def __init__(self, mx, bank, arm, proof):
        self.mx = mx
        self.bank = bank
        self.arm = arm
        self.proof = proof
        self.tests = []

    @contextmanager
    def install(self, g, q, head):
        if self.arm == "native":
            yield
            return
        from omlx.patches import qwen35_moe_routed_decode as m

        cls = q._Qwen4Verifier
        ff = cls._feed_forward
        base = m.routed_window
        original = m._window_down
        bank = self.bank
        arm = self.arm
        current = None
        seen = 0

        def enter(verifier, block, x):
            nonlocal current
            current = block
            try:
                return ff(verifier, block, x)
            finally:
                current = None

        def gate(plan, x, ids, scores):
            if current is None:
                return base(plan, x, ids, scores)
            if arm == "capture":
                bank["blocks"].append(Block(current, plan))
            block = bank["blocks"][seen]
            if block.plan is not plan or x.shape != (4, 2048):
                raise RuntimeError("Unexpected expert routing")
            if arm == "capture":
                bank["routes"].append([x, ids, scores])
            elif self.proof:
                self.tests.extend(
                    equal(self.mx, a, b)
                    for a, b in zip([x, ids, scores], bank["routes"][seen], strict=True)
                )
            if arm in ("joint", "both", "separate", "split"):
                mode = "vote2-bound" if arm == "joint" else "vote4-bound"
                return down(plan, block.gate(x, ids, mode), ids, scores)
            return base(plan, x, ids, scores)

        def down(plan, h, ids, scores):
            nonlocal seen
            if current is None:
                return original(plan, h, ids, scores)
            index = seen
            seen += 1
            y = (
                original(plan, h, ids, scores)
                if arm in ("capture", "mirror")
                else bank["blocks"][index].reduce(h, ids, scores, arm)
            )
            if arm == "capture":
                bank["values"].append((h, y))
            elif self.proof:
                self.tests.extend(
                    equal(self.mx, a, b)
                    for a, b in zip((h, y), bank["values"][index], strict=True)
                )
            return y

        with ExitStack() as restore:
            restore.enter_context(patch.object(cls, "_feed_forward", enter))
            restore.enter_context(patch.object(m, "routed_window", gate))
            restore.enter_context(patch.object(m, "_window_down", down))
            yield
        if seen != 40:
            raise RuntimeError(f"Missing expert mixtures {seen}")
