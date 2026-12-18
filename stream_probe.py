"""Detached tiles inside the native prefill step, with no cache substitution."""

from random import Random
from time import perf_counter_ns

from bulk_probe import compare

SPANS = (2048, 1024, 512)
MODES = ("native",) + tuple(
    (span if not submit else -span) for span in SPANS for submit in (False, True)
)
REPS = 8


def tiles(n, span):
    if type(n) is not int or n <= 0 or type(span) is not int or span not in SPANS:
        raise ValueError("Unexpected tile geometry")
    return [(i, min(n, i + span)) for i in range(0, n, span)]


def schedule(seed):
    rng = Random(619003 + seed)
    for _ in range(REPS // 2):
        indices = list(range(len(MODES)))
        rng.shuffle(indices)
        yield from indices
        yield from reversed(indices)


def bench(mx, seed, proof, calls, checks):
    if tuple(calls) != MODES or not all(proof):
        raise RuntimeError("Incomplete native comparison")

    def run(i):
        start = perf_counter_ns()
        result = calls[MODES[i]]()
        mx.eval(result)
        mx.synchronize()
        return perf_counter_ns() - start

    mx.synchronize()
    for i in range(len(MODES)):
        run(i)
    return dict(proof=proof, test=checks, times=[run(i) for i in schedule(seed)])


def experts(
    mx,
    seed,
    proof,
    x,
    live,
    route,
    order,
    gate,
    act,
    down,
    blend,
    shared,
    stages,
    native,
):
    def stream(mode, check=False):
        choices, weights = route()
        tokens, rows, experts, inverse = order(choices)
        n = x.shape[1]
        if rows.shape != experts.shape or rows.shape != (8 * n,):
            raise RuntimeError("Unexpected global route map")
        slices = []
        parts = []
        for start, end in tiles(n, abs(mode)):
            span = slice(start * 8, end * 8)
            ids = experts[span]
            joint = gate(tokens[rows[span]], ids)
            active = act(joint)
            result = down(active, ids)
            if mode < 0:
                mx.async_eval(result)
            if check:
                slices.append((joint, active, result))
            parts.append(result)
        mixed = blend(mx.concatenate(parts, axis=0), inverse, weights) + shared()
        if check:
            return [
                mx.concatenate(group, axis=0) for group in zip(*slices, strict=True)
            ] + [mixed]
        return mixed

    checks = []
    calls = {"native": native}
    for mode in MODES[1:]:
        checks.append(compare(mx, [*stages, live], stream(mode, True)))
        calls[mode] = lambda m=mode: stream(m)
    return bench(mx, seed, proof, calls, checks)


class Controls:
    """A read-only view of the block with the original unsplit gate projections."""

    def __init__(self, block, scores):
        self.block = block
        self.scores = scores

    def __getattr__(self, name):
        return getattr(self.block, name)

    def _project_gates(self, x):
        if len(self.scores) != 2 or any(
            v.shape[:2] != x.shape[:2] for v in self.scores
        ):
            raise RuntimeError("Gate slice mismatch")
        return self.scores


def delta(
    mx, seed, proof, block, x, live, before, inputs, fused, *, full_controls=False
):
    if any(
        (p.bits, p.group_size, p.mode) != (8, 64, "affine")
        for p in (block.in_proj_qkv, block.in_proj_z, block.in_proj_b, block.in_proj_a)
    ):
        raise RuntimeError("Unexpected delta input projection")

    def native():
        state = list(before)
        out = fused(block, x, state)
        return [out, *state]

    def stream(mode, check=False):
        # Same order as the outer scheduler. Carry conv and recurrent state
        # through every slice, with no change to the caller's live cache.
        state = list(before)
        parts = []
        stages = []
        gates = block._project_gates(x) if full_controls else None
        for start, end in tiles(x.shape[1], abs(mode)):
            piece = x[:, start:end]
            module = (
                Controls(block, [mx.contiguous(v[:, start:end]) for v in gates])
                if gates is not None
                else block
            )
            out = fused(module, piece, state)
            if mode < 0:
                mx.async_eval(out, *state)
            parts.append(out)
            if check:
                stages.append(
                    [
                        block.in_proj_qkv(piece),
                        block.in_proj_z(piece),
                        *module._project_gates(piece),
                    ]
                )
        result = [mx.concatenate(parts, axis=1), *state]
        if check:
            return [
                mx.concatenate(group, axis=1) for group in zip(*stages, strict=True)
            ] + result
        return result

    checks = []
    calls = {"native": native}
    for mode in MODES[1:]:
        checks.append(compare(mx, [*inputs, *live], stream(mode, True)))
        calls[mode] = lambda m=mode: stream(m)
    return bench(mx, seed, proof, calls, checks)
