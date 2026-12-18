"""Move the shared Q8 expert beside routing on cloned four-row target windows."""

from contextlib import contextmanager, ExitStack
from functools import cache
from random import Random
from unittest.mock import patch

from down_rows import Block
from expert_reuse import formats
from joint_probe import equal

ARMS = ("native", "mirror", "ordered", "early", "logits", "topk")
PREFIXES = ARMS[2:]
REPS = 12


def schedule(site):
    rng = Random(712931 + site)
    for _ in range(REPS // 2):
        seq = list(ARMS)
        rng.shuffle(seq)
        yield from seq
        yield from reversed(seq)


def ownership(mode):
    """Total workgroups and the number devoted to routing before shared work."""
    groups = {"early": 0, "ordered": 0, "logits": 512, "topk": 4}[mode]
    return 4 * 129 + groups, groups


ROUTER = r"""
    if (group<512) {
        uint job=group*2+simd_gid;
        uint row=job%4;
        uint expert=job/4;
        float acc[1];
        omlx_router_gemv_rows<T, K, 1>(router+expert*K, x+row*K, simd_lid, acc);
        if(simd_lid==0) logits[row*256+expert]=T(acc[0]);
        return;
    }
"""
SELECT = r"""
    if (group<4) {
        if (simd_gid==0)
            omlx_router_topk<T, 256>::template write<8>(
                logits+group*256,simd_lid,indices+group*8,scores+group*8);
        return;
    }
"""
SHARED = r"""
    const uint simd_gid=simdgroup_index_in_threadgroup;
    const uint simd_lid=thread_index_in_simdgroup;
    const uint group=threadgroup_position_in_grid.y;
    static_assert(NSG==2 && RPS==2 && K==2048 && NI==512 && NS==512 && TOPK==8,"layout");
    ROUTE
    const uint tile=group-SKIP;
    constexpr int ROWS=NSG*RPS;
    int b=tile/4;
    float result[2*RPS];
    const auto x_row=x+(tile%4)*K;
    const auto y_row=y+(tile%4)*513;
    {
    const auto x=x_row;
    const auto y=y_row;
    SHARED_DOT
    }
"""


@cache
def shared_kernel(mode):
    import mlx.core as mx
    from omlx.patches import qwen35_moe_routed_decode as m, qwen35_moe_router as r

    _, st, gt = formats(m)
    header = m._COMMON + m._format_header("st", st) + m._format_header("gt", gt)
    args = "x sg_w sg_s sg_b su_w su_s su_b g_w g_s g_b".split()
    outputs = ["y"]
    first = ""
    if mode == "logits":
        args.append("router")
        outputs.append("logits")
        header += r._GEMV_ROWS_HEADER
        first = ROUTER
    if mode == "topk":
        args.append("logits")
        outputs += ["indices", "scores"]
        header += r.TOPK_HEADER
        first = SELECT
    if m._GATE_UP_SHARED.count("TOPK * NI") != 2:
        raise RuntimeError("Unrecognized shared offsets")
    src = SHARED.replace("ROUTE", first).replace(
        "SHARED_DOT", m._GATE_UP_SHARED.replace("TOPK * NI", "0")
    )
    return mx.fast.metal_kernel(
        name="lab_shared_" + mode,
        input_names=args,
        output_names=outputs,
        header=header,
        source=src,
    )


@cache
def routed_kernels():
    import mlx.core as mx
    from omlx.patches import qwen35_moe_routed_decode as m

    rt, sd, _ = formats(m)

    def once(s, a, b):
        if s.count(a) != 1:
            raise RuntimeError("Incompatible routed geometry")
        return s.replace(a, b)

    gate = (
        once(m._GATE_UP_WINDOW_HEAD, "(TOPK * NI + NS + 1)", "(TOPK * NI)")
        + m._GATE_UP_ROUTED
        + "    }\n"
    )
    gate_up = mx.fast.metal_kernel(
        name="lab_separate_routed",
        input_names="x w scales biases rhs".split(),
        output_names=["y"],
        header=m._COMMON + m._format_header("rt", rt),
        source=gate,
    )
    head = once(m._DOWN_WINDOW_HEAD, "(TOPK * K + KS + 1)", "(TOPK * K)")
    shared = once(m._DOWN_SHARED_ROWS, "x + TOPK * K", "aux + window_row * 513")
    tail = m._DOWN_TAIL.replace("SHARED_VALUE", "part[TOPK*RPS+int(simd_lid)]").replace(
        "GATE_VALUE", "aux[window_row*513+512]"
    )
    down = mx.fast.metal_kernel(
        name="lab_separate_combine",
        input_names="x w scales biases sd_w sd_s sd_b rhs scores aux".split(),
        output_names=["y"],
        header=m._COMMON + m._format_header("rd", rt) + m._format_header("sd", sd),
        source=head + shared + tail + "    }\n",
    )
    return gate_up, down


class Overlap(Block):
    def __init__(self, layer, p):
        super().__init__(layer, p)
        self.layer = layer
        self.router = layer.gate.weight
        if (
            self.router.shape != (256, 2048)
            or self.router.dtype != p.dtype
            or p.router_logits is None
            or dict(p.gate_up_template)["NSG"] != 2
            or p.down_threadgroup != (32, 9, 1)
        ):
            raise RuntimeError("Require the BF16 router and folded Q6 plan")

    def pre(self, x, mode, add=()):
        import mlx.core as mx

        groups, skip = ownership(mode)
        p = self.plan
        shapes = [(4, 513)]
        dtypes = [p.dtype]
        if mode == "logits":
            shapes.append((4, 256))
            dtypes.append(p.dtype)
        elif mode == "topk":
            shapes.extend([(4, 8)] * 2)
            dtypes.extend([mx.uint32, p.dtype])
        return shared_kernel(mode)(
            inputs=[x, *p.shared_gate_up_operands, *add],
            template=p.gate_up_template + [("SKIP", skip)],
            grid=(32, 2 * groups, 1),
            threadgroup=(32, 2, 1),
            output_shapes=shapes,
            output_dtypes=dtypes,
        )

    def run(self, x, mode):
        import mlx.core as mx
        from omlx.patches import qwen35_moe_routed_decode as m

        p = self.plan
        if mode == "logits":
            aux, logits = self.pre(x, mode, [self.router])
        else:
            if mode == "early":
                (aux,) = self.pre(x, mode)
            logits = p.router_logits(x)
        if mode == "topk":
            aux, ids, scores = self.pre(x, mode, [logits])
        else:
            ids, scores = m.softmax_topk_rows(logits, 8, m.WINDOW_MAX_ROWS)
            if mode == "ordered":
                (aux,) = self.pre(mx.depends([x], [ids, scores])[0], mode)
        gate, down = routed_kernels()
        h = gate(
            inputs=[x, *p.gate_up_operands, ids],
            template=p.gate_up_template + [("M", 4)],
            grid=(32, 2 * 4 * 8 * 128, 1),
            threadgroup=(32, 2, 1),
            output_shapes=[(4, 4096)],
            output_dtypes=[p.dtype],
        )[0]
        y = down(
            inputs=[h, *p.down_operands, *p.shared_down_operands, ids, scores, aux],
            template=p.down_template + [("RPS", 4), ("M", 4)],
            grid=(32, 9 * 4 * 512, 1),
            threadgroup=p.down_threadgroup,
            output_shapes=[(4, 2048)],
            output_dtypes=[p.dtype],
        )[0]
        return logits, ids, scores, h, aux, y


class Trial:
    def __init__(self, mx, bank, arm, proof):
        self.mx, self.bank, self.arm, self.proof = mx, bank, arm, proof
        self.tests = []

    @contextmanager
    def install(self, g, q, head):
        if self.arm == "native":
            yield
            return
        from omlx.patches import qwen35_moe_routed_decode as m

        cls = q._Qwen4Verifier
        original = cls._feed_forward
        base = m.routed_window
        proj = m._window_down
        bank = self.bank
        seen = 0
        current = None
        saved = None

        def enter(verifier, layer, x):
            nonlocal current, seen, saved
            if (
                x.shape != (1, 4, 2048)
                or x.dtype != self.mx.bfloat16
                or current is not None
            ):
                raise RuntimeError("Unexpected expert inputs")
            current = layer
            saved = None
            try:
                z = x.reshape(4, 2048)
                if self.arm in ("capture", "mirror"):
                    y = original(verifier, layer, x)
                    if saved is None:
                        raise RuntimeError("Missing routed call")
                else:
                    op = bank["blocks"][seen]
                    if layer is not op.layer:
                        raise RuntimeError("Wrong order")
                    saved = op.run(z, self.arm)
                    y = saved[-1].reshape(x.shape)
                if self.arm == "capture":
                    bank["expected"].append((z, *saved))
                    self.mx.eval(bank["expected"][-1])
                elif self.proof:
                    self.tests.extend(
                        equal(self.mx, a, b)
                        for a, b in zip(
                            (z, *saved), bank["expected"][seen], strict=True
                        )
                    )
                seen += 1
                return y
            finally:
                current = None

        def gate(p, x, ids, scores):
            nonlocal saved
            if current is None:
                return base(p, x, ids, scores)
            if self.arm == "capture":
                bank["blocks"].append(Overlap(current, p))
            if bank["blocks"][seen].plan is not p:
                raise RuntimeError("Wrong execution plan")
            if self.proof:
                saved = (p.router_logits(x), ids, scores)
            else:
                saved = ()
            return base(p, x, ids, scores)

        def down(p, h, ids, scores):
            nonlocal saved
            result = proj(p, h, ids, scores)
            if current is not None and self.proof:
                saved = (*saved, h[:, :4096], h[:, 4096:], result)
            return result

        with ExitStack() as restore:
            restore.enter_context(patch.object(cls, "_feed_forward", enter))
            if self.arm in ("capture", "mirror"):
                restore.enter_context(patch.object(m, "routed_window", gate))
                restore.enter_context(patch.object(m, "_window_down", down))
            yield
        if seen != 40:
            raise RuntimeError("Expected exactly 40 layers")
