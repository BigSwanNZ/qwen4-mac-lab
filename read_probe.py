"""Measure dependent routed reads on copies of combined greedy verifier states."""

from contextlib import contextmanager, ExitStack
from functools import cache
from random import Random
from unittest.mock import patch

from down_rows import Block
from expert_reuse import formats
from joint_probe import equal

GROUPS = {"gate": ("gate",), "down": ("down",), "joint": ("gate", "down")}
CONTROLS = ("tag", "meta", "words", "read", "stride", "full")
ARMS = ("native", "mirror", *(k + "_" + v for k in GROUPS for v in CONTROLS))
PREFIXES = ("joint_read", "joint_stride", "joint_full")
REPS = 8
TILES = {"gate": 256, "down": 512}


def schedule(site):
    rng = Random(33802 + site)
    for _ in range(REPS // 2):
        keys = list(ARMS)
        rng.shuffle(keys)
        yield from keys
        yield from reversed(keys)


@contextmanager
def combined(scopes):
    """Run both detached forwards with the paired mixer and the fold with dynamic rows."""
    mixer, live = scopes
    h = dict(calls=0, active=0)
    b = dict(calls=0, active=0)
    if live.get() is not None:
        raise RuntimeError("Cannot nest a replay under live selection")
    with mixer(h):
        token = live.set([b, None])
        try:
            yield
        finally:
            live.reset(token)
    if h != dict(active=2, calls=162, down=162) or b != dict(active=1, calls=3):
        raise RuntimeError(f"Incomplete combined replay {h} {b}")


def offsets(width, lane, stride):
    """Halfword addresses within one packed row and its two affine arrays."""
    if width not in (2048, 512) or not 0 <= lane < 32:
        raise ValueError("Unsupported Q6 geometry")
    if stride:
        return [
            [3 * (lane + 32 * i) + j for i in range(width // 256) for j in range(3)],
            [lane // 8 + 4 * i for i in range(width // 256)],
        ]
    return [
        [2 * (lane + 32 * i) + j for i in range(width * 3 // 512) for j in range(2)],
        [2 * lane + j for j in range(2)] if lane < width // 128 else [],
    ]


# Each receipt covers four full Q6 output rows, with checksums mod 2**32.
# In stride mode the eight lanes sharing a quantization group load the same
# metadata. A per-lane shift preserves its contribution after the SIMD sum.
HEADER = r"""
template<int W, int MODE, typename T>
inline uint charge(const device uint* words, const device T* scales,
                   const device T* biases, uint row, uint lane){
    const device uint* codes=words+row*(W*3/16);
    const device uint* s=(const device uint*)scales+row*(W/128);
    const device uint* b=(const device uint*)biases+row*(W/128);
    uint total=0;
    if constexpr (MODE==1 || MODE==3) {
        if(lane<W/128) total+=s[lane]+b[lane];
    }
    if constexpr (MODE==2 || MODE==3) {
        for(uint j=0;j<W*3/512;++j) total+=codes[j*32+lane];
    }
    if constexpr (MODE==4) {
        const device ushort* p=(const device ushort*)codes;
        for(uint j=0;j<W/256;++j){
            uint start=3*(lane+j*32);
            for(uint i=0;i<3;++i) total+=uint(p[start+i])<<(16*((start+i)&1));
            uint idx=4*j+(lane>>3);
            uint pair=uint(((const device ushort*)s)[idx])+uint(((const device ushort*)b)[idx]);
            total+=pair<<(16*(idx&1));
        }
    }
    return total;
}
"""

GATE = r"""
    static_assert(TOPK==8 && NI==512 && K==2048 && NSG==2 && RPS==2 && M==4, "wrong gate");
    const int slot=b/128;
    const int out_row=(b%128)*4+int(simd_gid)*2;
    const uint expert=rhs[slot];
    const uint tile=out_row/2;
    const uint idx=(window_row*8+slot)*256+tile;
    uint acc=0;
    for(uint i=0;i<2;++i){
        uint row=expert*1024+out_row+i;
        acc+=charge<K,MODE>(w,scales,biases,row,simd_lid);
        acc+=charge<K,MODE>(w,scales,biases,row+512,simd_lid);
    }
    STORE_RECEIPT
    if(simd_lid<2) {
        int offset=slot*512+out_row+simd_lid;
        y[offset]=saved[window_row*4609+offset];
    }
"""

DOWN = r"""
    {
      static_assert(TOPK==8 && N==2048 && K==512 && RPS==4 && M==4, "wrong down");
      const uint expert=rhs[slot];
      const uint tile=out_row/4;
      const uint idx=(window_row*8+slot)*512+tile;
      uint acc=0;
      for(uint i=0;i<4;++i) {
          acc+=charge<K,MODE>(w,scales,biases,expert*2048+out_row+i,simd_lid);
          result[i]=float(saved[(window_row*8+slot)*2048+out_row+i]);
      }
      STORE_RECEIPT
    }
"""

TAG = r"""
    if(simd_lid==0) receipt[idx]=expert*65537u+idx+((const device ushort*)x)[0]+amount;
"""
RECEIPT = "uint amount=simd_sum(acc);" + TAG


def source(m, stage, mode):
    rt, shared, gate = formats(m)
    if stage == "gate":
        header = (
            m._COMMON
            + m._format_header("rt", rt)
            + m._format_header("st", shared)
            + m._format_header("gt", gate)
        )
        names = (
            "x w scales biases rhs sg_w sg_s sg_b su_w su_s su_b g_w g_s g_b".split()
        )
        head = m._GATE_UP_WINDOW_HEAD + m._GATE_UP_SHARED
        if mode == "full":
            body = (
                m._GATE_UP_ROUTED
                + """
            const uint idx=(window_row*8+slot)*256+out_row/2;
            const uint amount=0;
            """
                + TAG
            )
        else:
            body = GATE.replace("STORE_RECEIPT", RECEIPT)
    elif stage == "down":
        header = m._COMMON + m._format_header("rd", rt) + m._format_header("sd", shared)
        names = "x w scales biases sd_w sd_s sd_b rhs scores".split()
        head = m._DOWN_WINDOW_HEAD + m._DOWN_SHARED_ROWS
        tail = m._DOWN_TAIL.replace(
            "SHARED_VALUE", "part[TOPK*RPS+int(simd_lid)]"
        ).replace("GATE_VALUE", "x[TOPK*K+KS]")
        pivot = "    if (simd_lid == 0) {"
        if tail.count(pivot) != 1:
            raise RuntimeError("Unknown down mixture")
        if mode == "capture":
            insert = """
            if(slot<TOPK && simd_lid==0) for(int i=0;i<RPS;++i)
                partial[(window_row*8+slot)*N+out_row+i]=T(result[i]);
            """
            return header, names, head + tail.replace(pivot, insert + pivot) + "    }\n"
        if mode == "full":
            insert = (
                """
            if(slot<TOPK) {
                const uint expert=rhs[slot];
                const uint idx=(window_row*8+slot)*512+out_row/4;
                const uint amount=0;
            """
                + TAG
                + "}\n"
            )
            body = tail.replace(pivot, insert + pivot)
        else:
            body = DOWN.replace("STORE_RECEIPT", RECEIPT) + tail[tail.index(pivot) :]
    else:
        raise ValueError("Invalid expert stage")
    if mode != "full":
        names.append("saved")
    return header + HEADER, names, head + body + "    }\n"


@cache
def build(stage, mode):
    import mlx.core as mx
    from omlx.patches import qwen35_moe_routed_decode as m

    header, names, src = source(m, stage, mode)
    return mx.fast.metal_kernel(
        name=f"lab_read_{stage}_{mode}",
        input_names=names,
        output_names=["y", "partial" if mode == "capture" else "receipt"],
        source=src,
        header=header,
    )


def invoke(p, stage, mode, x, ids, scores, saved):
    import mlx.core as mx

    if stage == "gate":
        inputs = [x, *p.gate_up_operands, ids, *p.shared_gate_up_operands]
        template = p.gate_up_template + [("M", 4)]
        grid = (32, p.gate_up_grid[1] * 4, 1)
        group = (32, 2, 1)
        shape = (4, 4609)
    else:
        inputs = [x, *p.down_operands, *p.shared_down_operands, ids, scores]
        template = p.down_template + [("RPS", 4), ("M", 4)]
        grid = (32, 9 * 512 * 4, 1)
        group = p.down_threadgroup
        shape = (4, 2048)
    capture = mode == "capture"
    if mode not in ("capture", "full"):
        inputs.append(saved)
        template = template + [("MODE", CONTROLS.index(mode))]
    return build(stage, mode)(
        inputs=inputs,
        template=template,
        grid=grid,
        threadgroup=group,
        output_shapes=[shape, (4, 8, 2048 if capture else TILES[stage])],
        output_dtypes=[p.dtype, p.dtype if capture else mx.uint32],
    )


def expected(mx, stage, weights, x, ids):
    """Independent reference sums on full tensors indexed by actual routes."""
    gate = stage == "gate"
    n = TILES[stage]
    tag = (
        mx.view(x, mx.uint16)[:, 0].astype(mx.uint32)[:, None, None]
        + ids[:, :, None] * 65537
        + mx.arange(32 * n, dtype=mx.uint32).reshape(4, 8, n)
    )

    def reduce(a):
        raw = mx.view(a, mx.uint32)
        rows = mx.sum(raw[ids], axis=-1)
        if gate:
            rows = rows[:, :, :512] + rows[:, :, 512:]
        return mx.sum(rows.reshape(4, 8, n, -1), axis=-1).astype(mx.uint32)

    packed, scale, bias = map(reduce, weights)
    meta = scale + bias
    return dict(
        tag=tag,
        meta=tag + meta,
        words=tag + packed,
        read=tag + packed + meta,
        stride=tag + packed + meta * 8,
        full=tag,
    )


class Trial:
    def __init__(self, mx, bank, arm, proof):
        self.mx, self.bank, self.arm, self.proof = mx, bank, arm, proof
        key, _, self.mode = arm.partition("_")
        self.active = GROUPS.get(key, ())
        self.tests = []
        self.marks = []
        self.refs = []

    def finish(self):
        if self.arm == "capture":
            # Verification is outside timing and reads all true routed inputs.
            for i, block in enumerate(self.bank["blocks"]):
                x, ids, _, h, _, _ = self.bank["values"][i]
                if not self.mx.all(ids < 256).item():
                    raise RuntimeError("Invalid route")
                for stage, weights, z in (
                    ("gate", block.weights, x),
                    ("down", block.down, h),
                ):
                    refs = expected(self.mx, stage, weights, z, ids)
                    self.mx.eval(list(refs.values()))
                    self.bank[stage].append(refs)
        if len(self.marks) != len(self.active) * 40:
            raise RuntimeError("Missing device receipt")
        if self.marks:
            passed = [
                equal(self.mx, a, b) for a, b in zip(self.marks, self.refs, strict=True)
            ]
            if not self.mx.all(self.mx.stack(passed)).item():
                raise RuntimeError(
                    f"Changed read checksum {self.arm} {[i for i, v in enumerate(passed) if not v.item()][:5]}"
                )
            self.bank["receipts"].append(sum(x.size for x in self.marks))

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
        current = None
        seen = 0

        def enter(verifier, block, x):
            nonlocal current
            current = block
            try:
                return ff(verifier, block, x)
            finally:
                current = None

        def custom(p, stage, x, ids, scores):
            idx = 3 if stage == "gate" else 5
            value, mark = invoke(
                p, stage, self.mode, x, ids, scores, bank["values"][seen][idx]
            )
            self.marks.append(mark)
            self.refs.append(bank[stage][seen][self.mode])
            return value

        def gate(p, x, ids, scores):
            if current is None:
                return base(p, x, ids, scores)
            if self.arm == "capture":
                bank["blocks"].append(Block(current, p))
            if (
                bank["blocks"][seen].plan is not p
                or x.shape != (4, 2048)
                or ids.shape != scores.shape
                or ids.shape != (4, 8)
                or ids.dtype != self.mx.uint32
            ):
                raise RuntimeError("Wrong verifier plan")
            if self.arm == "capture":
                bank["values"].append([x, ids, scores])
            elif self.proof:
                self.tests.extend(
                    equal(self.mx, a, b)
                    for a, b in zip(
                        (x, ids, scores), bank["values"][seen][:3], strict=True
                    )
                )
            if "gate" in self.active:
                return down(p, custom(p, "gate", x, ids, scores), ids, scores)
            return base(p, x, ids, scores)

        def down(p, h, ids, scores):
            nonlocal seen
            if current is None:
                return original(p, h, ids, scores)
            if self.arm == "capture":
                y, partial = invoke(p, "down", "capture", h, ids, scores, None)
                bank["values"][seen].extend([h, y, partial])
            else:
                y = (
                    custom(p, "down", h, ids, scores)
                    if "down" in self.active
                    else original(p, h, ids, scores)
                )
                if self.proof:
                    self.tests.extend(
                        equal(self.mx, a, b)
                        for a, b in zip((h, y), bank["values"][seen][3:5], strict=True)
                    )
            seen += 1
            return y

        with ExitStack() as restore:
            restore.enter_context(patch.object(cls, "_feed_forward", enter))
            restore.enter_context(patch.object(m, "routed_window", gate))
            restore.enter_context(patch.object(m, "_window_down", down))
            yield
        if seen != 40:
            raise RuntimeError(f"Unexpected layer count {seen}")
