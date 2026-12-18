"""Paired first-target, real draft chain and dependent target on detached caches."""

from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from copy import copy
import random
from time import perf_counter_ns as clock
from unittest.mock import patch

from branch_replay import SITES, forward, rollback
from gdn_probe import check, position, snapshot
from replay_cache import copy_cache

HEAD = ("target", "fold", "tail1", "tail2")
GDN = ("input", "output")
QSA = ("prologue", "out")
PROJ = GDN + QSA
COUNTS = dict(
    input=30,
    output=30,
    step=30,
    prologue=10,
    out=10,
    hc=81,
    experts=40,
    **dict.fromkeys(HEAD, 1),
)
ARMS = {
    "native": (),
    "mirror": (),
    "input": GDN[:1],
    "output": GDN[1:],
    "step": ("step",),
    "sparse": QSA,
    "hc": ("hc",),
    "target": HEAD[:1],
    "fold": HEAD[1:2],
    "tail1": HEAD[2:3],
    "tail2": HEAD[3:],
    "draft": HEAD[1:],
    "vocab": HEAD,
    "projections": PROJ,
    "mix": PROJ + ("hc",),
    "joint": PROJ + ("hc",) + HEAD,
    "experts": ("experts",),
    "expert_vocab": ("experts",) + HEAD,
}
REPS = 10


def schedule(site):
    rng = random.Random(81733 + site)
    for _ in range(REPS // 2):
        labels = list(ARMS)
        rng.shuffle(labels)
        yield from labels
        yield from reversed(labels)


def equal(mx, a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise RuntimeError("Changed replay metadata")
    return mx.array_equal(mx.view(a, mx.uint8), mx.view(b, mx.uint8))


def arrays(y):
    if isinstance(y, tuple):
        return [v for v in y if v is not None]
    return [y]


class Tap:
    """Record or reuse a stage while retaining its actual predecessor edges."""

    def __init__(self, mx, bank, arm, proof):
        self.mx, self.bank, self.arm, self.proof = mx, bank, arm, proof
        self.counts = Counter()
        self.skips = Counter()
        self.tests = []

    def call(self, name, deps, op, *args, **kwargs):
        i = self.counts[name]
        self.counts[name] += 1
        if self.arm == "capture":
            out = op(*args, **kwargs)
            self.bank[name].append((deps, out))
            return out
        if name in ARMS[self.arm]:
            self.skips[name] += 1
            prior, y = self.bank[name][i]
            if self.proof:
                self.tests.extend(
                    equal(self.mx, a, b) for a, b in zip(deps, prior, strict=True)
                )
            ready = iter(self.mx.depends(arrays(y), deps))
            if isinstance(y, tuple):
                return tuple(None if v is None else next(ready) for v in y)
            return next(ready)
        return op(*args, **kwargs)

    def verify(self):
        if self.arm == "native":
            if self.counts:
                raise RuntimeError("Native path intercepted")
            return
        if self.counts != COUNTS:
            raise RuntimeError(f"Unexpected stage counts {self.counts}")
        expected = (
            {} if self.arm == "capture" else {k: COUNTS[k] for k in ARMS[self.arm]}
        )
        if self.skips != expected:
            raise RuntimeError("Incorrect substitution count")

    @contextmanager
    def install(self, g, q, head):
        if self.arm == "native":
            yield
            return
        old = type(head).__call__
        verify = g._qwen4_verify
        step = g.qwen4_verify_step_fused
        attn = q.Qwen4ExpAttention
        start, finish = attn._fused_prologue, attn._fused_output
        hc = q.Qwen4ExpGatedResidual
        mix = hc.__call__
        ff = q._Qwen4Verifier._feed_forward
        index = 0
        nested = False

        def gated(plan, x, cache):
            def run_in(v):
                return self.call("input", [v], plan[0], v)

            def run_out(v):
                return self.call("output", [v], plan[1], v)

            return verify((run_in, run_out, *plan[2:]), x, cache)

        def update(*args, **kw):
            if args[0].shape[1] != 4 or args[1] is None or args[6] is None:
                raise RuntimeError("Unexpected recurrence")
            return self.call("step", [args[0], args[1], args[6]], step, *args, **kw)

        def before(layer, x, past, positions):
            if index:  # After the target vocabulary call these are MTP layers.
                return start(layer, x, past, positions)
            deps = [x] if positions is None else [x, positions]
            return self.call("prologue", deps, start, layer, x, past, positions)

        def after(layer, x, rows):
            if index:
                return finish(layer, x, rows)
            return self.call("out", [x], finish, layer, x, rows)

        def residual(layer, hyper_input, target_verify=False, write=None):
            nonlocal nested
            if nested or index:
                return mix(layer, hyper_input, target_verify=target_verify, write=write)
            nested = True
            try:
                return self.call(
                    "hc",
                    [hyper_input, *(write or ())],
                    mix,
                    layer,
                    hyper_input,
                    target_verify=target_verify,
                    write=write,
                )
            finally:
                nested = False

        def expert(verifier, layer, x):
            return self.call("experts", [x], ff, verifier, layer, x)

        def vocab(layer, x):
            nonlocal index
            if layer is not head:
                return old(layer, x)
            label = HEAD[index]
            if x.size // x.shape[-1] != (4 if index == 0 else 1):
                raise RuntimeError("Changed vocabulary projection")
            index += 1
            return self.call(label, [x], old, layer, x)

        with ExitStack() as restore:
            for obj, key, fn in (
                (g, "_qwen4_verify", gated),
                (g, "qwen4_verify_step_fused", update),
                (attn, "_fused_prologue", before),
                (attn, "_fused_output", after),
                (hc, "__call__", residual),
                (q._Qwen4Verifier, "_feed_forward", expert),
                (type(head), "__call__", vocab),
            ):
                restore.enter_context(patch.object(obj, key, fn))
            yield
        self.verify()


def measure(
    bg,
    batch,
    state,
    site,
    *,
    hc=False,
    dispatch=False,
    down=False,
    mixer=False,
    launch=False,
    expert=None,
    overlap=False,
):
    if site not in SITES:
        return {}
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language as q
    from omlx.patches import qwen35_gdn_prework as g

    if (
        state.copy_drafts
        or state.drafts.size != 3
        or state.head_clone
        or bg._live_processors(bg._proc_list(batch), 4)
    ):
        raise RuntimeError("Expected a plain depth-three head")
    if sum(map(bool, (hc, down, mixer, dispatch, launch, expert))) > 1:
        raise ValueError("Use a single replay family")
    factory, arms, order = Tap, tuple(ARMS), schedule
    if hc:
        import hc_rows

        factory, arms, order = hc_rows.Trial, hc_rows.ARMS, hc_rows.schedule
    if down:
        import down_rows

        factory, arms, order = down_rows.Trial, down_rows.ARMS, down_rows.schedule
    if mixer:
        import mixer_rows

        factory, arms, order = mixer_rows.Trial, mixer_rows.ARMS, mixer_rows.schedule
    if overlap and not expert:
        raise ValueError("Overlap requires combined scopes")
    receipts = launch or (expert and not overlap)
    if expert:
        import read_probe

        module = read_probe
        if overlap:
            import overlap_probe

            module = overlap_probe
        factory, arms, order = module.Trial, module.ARMS, module.schedule
        align = int(getattr(batch.model, "_omlx_mtp_commit_align", 0) or 0)
        dist = align - len(batch.tokens[0]) % align if align else 0
        if state.boundary_emit_pending or 0 < dist <= 4:
            raise RuntimeError("Cannot replay across an alignment boundary")
    if launch:
        import launch_probe

        factory, arms, order = (
            launch_probe.Trial,
            launch_probe.ARMS,
            launch_probe.schedule,
        )
    if dispatch:
        import dispatch_probe

        factory, arms, order = (
            dispatch_probe.Trial,
            dispatch_probe.ARMS,
            dispatch_probe.schedule,
        )
    model = batch.model
    head = bg._mtp_language_model(model).lm_head
    source = batch.prompt_cache
    base = position(source)
    original = [(int(c.offset), int(c._index_offset)) for c in state.mtp_cache]
    inputs = mx.concatenate([state.next_main, state.drafts])[None, :]
    bank = defaultdict(list)

    def run(arm, proof, accepted=1):
        if expert:
            with read_probe.combined(expert):
                return replay(arm, proof, accepted)
        return replay(arm, proof, accepted)

    def replay(arm, proof, accepted):
        cache = copy_cache(source)
        s = copy(state)
        s.mtp_cache = copy_cache(state.mtp_cache)
        bg._mtp_head_trim_to(s.mtp_cache, s.hist_offset)
        if any(c.offset != s.hist_offset for c in s.mtp_cache):
            raise RuntimeError("Incorrect fold start")
        mx.eval(inputs, [c.state for c in cache + s.mtp_cache])
        mx.synchronize()
        tap = factory(mx, bank, arm, proof)
        with tap.install(g, q, head):
            begin = clock()
            first = forward(bg, model, inputs, cache)
            host = clock()
            if dispatch:
                tap.built()
            targets = bg._greedy_targets(bg._logprobs(first[0][0]))
            if receipts:
                mx.eval(targets, first[1], tap.marks)
                boundary = len(tap.marks)
            else:
                mx.eval(targets, first[1])
            pivot = clock()
            # Controlled prefix. Submit drafts before target rollback, as on
            # the active worker. Auxiliary proofs also cover other lengths.
            committed = mx.concatenate(
                [
                    inputs[0, 1 : accepted + 1],
                    targets[accepted : accepted + 1].astype(inputs.dtype),
                ]
            )
            bg._chain_next_drafts(
                batch, s, first[1][:, : accepted + 1], committed, None
            )
            submitted = clock()
        rollback(bg, model, cache, first, base, 4, accepted)
        if proof:
            left = snapshot(mx, cache, first)
        following = mx.concatenate([committed[-1:], s.drafts])[None, :]
        second = forward(bg, model, following, cache)
        if receipts:
            mx.eval(second[0], second[1], tap.marks[boundary:])
        else:
            mx.eval(second[0], second[1])
        rollback(bg, model, cache, second, base + accepted + 1, 4, 3)
        mx.synchronize()
        end = clock()
        if receipts:
            tap.finish()
        if (
            s.hist_offset != state.hist_offset + accepted + 1
            or len(s.draft_lps) != 3
            or any(
                c.offset != s.hist_offset + 2 or c._index_offset != c.offset
                for c in s.mtp_cache
            )
        ):
            raise RuntimeError("Draft cache or depth changed")
        if proof:
            if tap.tests and not mx.all(mx.stack(tap.tests)).item():
                raise RuntimeError("Changed predecessor for " + arm)
            extra = [s.drafts, *s.draft_lps, *(v for c in s.mtp_cache for v in c.state)]
            saved = [mx.array(v) for v in extra]
            mx.eval(saved)
            return left + snapshot(mx, cache, second), saved, len(tap.tests)
        spans = [host - begin, pivot - host, submitted - pivot, end - submitted]
        if dispatch:
            spans.append(tap.delay)
        return spans

    if dispatch:
        # The first sparse verification at a new length can force kernel checks.
        # Pay that setup before counting explicit evaluation calls in all arms.
        run(arms[0], False)
    ref, dref, _ = run(arms[0] if dispatch else "native", True)
    checks = []
    for arm in arms[1:] if dispatch else ("capture", *arms[1:]):
        other, ds, pre = run(arm, True)
        hits = check(mx, ref, other)
        passed = [equal(mx, a, b) for a, b in zip(dref, ds, strict=True)]
        if not mx.all(mx.stack(passed)).item():
            raise RuntimeError("Different dependent draft")
        checks.append([hits, len(passed), pre])
        del other, ds
    del ref, dref
    timings = [run(arm, False) for arm in order(site)]
    if position(source) != base or original != [
        (int(c.offset), int(c._index_offset)) for c in state.mtp_cache
    ]:
        raise RuntimeError("Source moved")
    result = dict(site=site, proof=checks, times=timings)
    if dispatch:
        result["calls"] = bank["calls"]
    if launch:
        result["receipts"] = bank["receipts"]
        result["bytes"] = bank["bytes"]
    if expert and not overlap:
        result["receipts"] = bank["receipts"]
    if hc or down or mixer or expert:
        prefixes = ("pair", "quad")
        if down:
            prefixes = down_rows.PREFIXES
        if mixer:
            prefixes = mixer_rows.PREFIXES
        if expert:
            prefixes = module.PREFIXES
        result["prefixes"] = []
        for count in (0, 2, 3):
            ref, dref, _ = run("native", True, count)
            # Use a matching proof bank even if the controlled fold length changes.
            for arm in prefixes:
                other, ds, pre = run(arm, True, count)
                hits = check(mx, ref, other)
                matched = [equal(mx, a, b) for a, b in zip(dref, ds, strict=True)]
                if not mx.all(mx.stack(matched)).item():
                    raise RuntimeError("Changed branch after partial commit")
                result["prefixes"].append([count, hits, len(matched), pre])
                del other, ds
            del ref, dref
    return result
