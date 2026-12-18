"""Price real layer boundaries on detached verifier and draft caches only."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import cache
from random import Random
from unittest.mock import patch

from joint_probe import HEAD, arrays, equal

# Actual fused boundaries on the installed model. Norm and residual write are
# already part of down. GDN has a stacked qkv/z/b/a input projection.
COUNTS = dict(down=81, up=81, entry=30, exit=30, draft=3)
GROUPS = {k: (k,) for k in COUNTS}
GROUPS.update(hc=("down", "up"), gdn=("entry", "exit"), all=tuple(COUNTS))
CONTROLS = ("ready", "edge", "stamp", "copy", "extra")
ARMS = ("native", "mirror", *(k + "_" + v for k in GROUPS for v in CONTROLS))
REPS = 6


def schedule(site):
    rng = Random(63278 + site)
    for _ in range(REPS // 2):
        labels = list(ARMS)
        rng.shuffle(labels)
        yield from labels
        yield from reversed(labels)


def words(sizes):
    if not sizes or any(n <= 0 or n % 4 for n in sizes):
        raise ValueError("Need whole 32-bit words")
    return tuple(n // 4 for n in sizes)


def source(dep_count, lengths, copy, tail):
    # Distinct salts identify every launch. The low bit also depends on live
    # data. The final mixer's four padding floats per stream are never read.
    names = ["salt"] + [f"dep{i}" for i in range(dep_count)]
    outputs = ["receipt"]
    low = " ^ ".join(f"((const device ushort*)dep{i})[0]" for i in range(dep_count))
    lines = [
        "uint t=thread_position_in_grid.x;",
        f"if(t==0) receipt[0]=salt[0] | (({low})&1u);",
    ]
    if copy:
        for i, n in enumerate(lengths):
            names.append(f"src{i}")
            outputs.append(f"dst{i}")
            raw = f"((const device uint*)src{i})[t]"
            if tail == "down" and i == len(lengths) - 1:
                raw = f"(t%260<256 ? {raw} : 0u)"
            if tail == "up" and i == 1:
                raw = "0u"
            lines.append(f"if(t<{n}u) ((device uint*)dst{i})[t]={raw};")
    return names, outputs, "\n".join(lines)


@cache
def kernel(dep_count, lengths, copy, tail):
    import mlx.core as mx

    names, outputs, body = source(dep_count, lengths, copy, tail)
    key = "_".join(map(str, (dep_count, *lengths, int(copy), tail or "full")))
    return mx.fast.metal_kernel(
        name="lab_stage_" + key, input_names=names, output_names=outputs, source=body
    )


class Boundary:
    def __init__(self, mx, deps, values, tail, tag):
        self.deps = deps
        self.saved = arrays(values)
        self.layout = (
            None
            if not isinstance(values, tuple)
            else tuple(v is not None for v in values)
        )
        self.tag = tag
        self.tail = tail
        self.salt = mx.array([tag * 2], dtype=mx.uint32)
        self.lengths = words([x.nbytes for x in self.saved])
        self.signatures = {}
        if not all(a.dtype in (mx.bfloat16, mx.float32) for a in self.saved):
            raise RuntimeError("Unexpected output dtype")
        if tail == "down" and (
            self.saved[-1].shape != (4, 4, 260) or self.saved[-1].dtype != mx.float32
        ):
            raise RuntimeError("Final mixer layout changed")
        if tail == "up" and self.saved[-1].shape != (4, 4):
            raise RuntimeError("Final injection changed")
        for copy in (False, True):
            self.signatures[copy] = (
                kernel(len(deps), self.lengths, copy, tail),
                dict(
                    grid=(max(self.lengths) if copy else 1, 1, 1),
                    threadgroup=(256 if copy else 1, 1, 1),
                    output_shapes=[(1,)]
                    + ([x.shape for x in self.saved] if copy else []),
                    output_dtypes=[mx.uint32]
                    + ([x.dtype for x in self.saved] if copy else []),
                ),
            )

    def replace(self, tap, deps, actual):
        mx = tap.mx
        if tap.proof:
            for a, b in zip(deps, self.deps, strict=True):
                if self.tail == "up" and a.shape == (4, 4, 260):
                    a, b = a[:, :, :256], b[:, :, :256]
                tap.tests.append(equal(mx, a, b))
        data = actual if actual is not None else self.saved
        if tap.mode == "ready":
            data = mx.depends(data, deps)
        else:
            if tap.mode == "edge":
                mark = mx.depends([self.salt], deps)[0]
            else:
                copying = tap.mode in ("copy", "extra")
                fn, kw = self.signatures[copying]
                out = fn(inputs=[self.salt, *deps, *(data if copying else ())], **kw)
                mark = out[0]
                if copying:
                    data = out[1:]
            tap.marks.append(mark)
            tap.tags.append(self.tag)
            data = mx.depends(data, [mark])
        if tap.proof:
            for i, (a, b) in enumerate(zip(data, self.saved, strict=True)):
                if self.tail == "up" and i == 1:
                    continue
                if self.tail == "down" and i == len(data) - 1:
                    a, b = a[:, :, :256], b[:, :, :256]
                tap.tests.append(equal(mx, a, b))
        if self.layout is None:
            return data[0]
        it = iter(data)
        return tuple(next(it) if present else None for present in self.layout)


class Trial:
    def __init__(self, mx, bank, arm, proof):
        self.mx, self.bank, self.arm, self.proof = mx, bank, arm, proof
        self.counts = Counter()
        self.tests = []
        self.marks = []
        self.tags = []
        group, _, self.mode = arm.partition("_")
        self.active = GROUPS[group] if self.mode else ()
        self.last = None
        self.splices = 0

    def stage(self, name, deps, fn, *args):
        idx = self.counts[name]
        self.counts[name] += 1
        if self.arm == "capture":
            values = fn(*args)
            if isinstance(values, list):
                values = tuple(values)
            tail = name if idx == 80 else ""
            bound = Boundary(self.mx, deps, values, tail, sum(self.counts.values()))
            self.bank[name].append(bound)
            return values
        if name in self.active:
            self.splices += 1
            actual = None
            if self.mode == "extra":
                value = fn(*args)
                actual = arrays(tuple(value) if isinstance(value, list) else value)
            return self.bank[name][idx].replace(self, deps, actual)
        return fn(*args)

    def finish(self):
        # Called after the final timer. Both evaluation boundaries explicitly
        # requested the sibling markers, including in measured trials.
        if self.arm == "native":
            return
        if self.arm == "capture":
            self.bank["bytes"] = {
                key: sum(sum(b.lengths) * 4 for b in self.bank[key]) for key in COUNTS
            }
            self.mx.eval(
                [
                    v
                    for key in COUNTS
                    for b in self.bank[key]
                    for v in (b.salt, *b.saved, *b.deps)
                ]
            )
            return
        expected = sum(COUNTS[k] for k in self.active)
        if self.splices != expected:
            raise RuntimeError("Wrong substitution count")
        if self.mode == "ready":
            expected = 0
        if len(self.marks) != expected or len(set(self.tags)) != expected:
            raise RuntimeError("Incomplete receipt set")
        if self.marks:
            receipts = self.mx.concatenate(self.marks).tolist()
            if [x >> 1 for x in receipts] != self.tags or (
                self.mode == "edge" and any(x & 1 for x in receipts)
            ):
                raise RuntimeError("Missing dispatch receipt")
        self.bank["receipts"].append(len(self.marks))

    @contextmanager
    def install(self, g, q, head):
        if self.arm == "native":
            yield
            return
        h = q.hc_fused
        down, up = h._kernel_norm_down, h._kernel_up_mix
        verify = g._qwen4_verify
        vocab = type(head).__call__
        index = 0
        borders = 0

        def first(*args):
            if index:
                return down(*args)
            _, flat, write, rows, *_ = args
            if rows != 4:
                raise RuntimeError("Unexpected mixer width")
            return self.stage("down", [flat, *(write or ())], down, *args)

        def last(*args):
            if index:
                return up(*args)
            value = self.stage("up", list(args[:2]), up, *args)
            self.last = value[0]
            return value

        def recurrent(plan, x, cache):
            nonlocal borders
            if (
                index
                or plan[0]._n != 12352
                or plan[0]._k != 2048
                or plan[1]._n != 2048
                or plan[1]._k != 4096
            ):
                raise RuntimeError("Unexpected stacked GDN plan")
            if self.proof:
                self.tests.append(equal(self.mx, self.last, x.reshape(4, 2048)))
                borders += 1

            def entry(v):
                return self.stage("entry", [v], plan[0], v)

            def finish(v):
                return self.stage("exit", [v], plan[1], v)

            return verify((entry, finish, *plan[2:]), x, cache)

        def logits(layer, x):
            nonlocal index
            if layer is not head:
                return vocab(layer, x)
            if x.size != (4 if index == 0 else 1) * 2048:
                raise RuntimeError("Unexpected vocabulary shape")
            index += 1
            if index == 1:
                return vocab(layer, x)
            return self.stage("draft", [x], vocab, layer, x)

        with ExitStack() as stack:
            for obj, name, fn in (
                (h, "_kernel_norm_down", first),
                (h, "_kernel_up_mix", last),
                (g, "_qwen4_verify", recurrent),
                (type(head), "__call__", logits),
            ):
                stack.enter_context(patch.object(obj, name, fn))
            yield
        if (
            index != len(HEAD)
            or self.counts != COUNTS
            or (self.proof and borders != 30)
        ):
            raise RuntimeError(f"Invalid launch coverage {self.counts}")
