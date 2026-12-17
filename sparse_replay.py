"""Replay one target window, its cache commit, and a dependent stock window."""

from collections import defaultdict
from contextlib import contextmanager
import random
from time import perf_counter_ns as clock

from gdn_probe import position, snapshot, check
from replay_cache import copy_cache
from sparse_kernels import adapt, packed_mask, packed_attention

ARMS = ("stock", "mirror", "score", "select", "read", "group", "shared")
STAGES = ("score", "select", "read", "group_select", "group_read", "shared_read")
REPS = 7


def order(width, arms):
    rng = random.Random(21047 + width)
    labels = list(arms)
    rng.shuffle(labels)
    for i in range(REPS):
        for label in labels[i % len(labels) :] + labels[: i % len(labels)]:
            yield i, label


def score(mx, iq, bank, first, rows):
    # Preserve the one-query FP32 product and its contiguous input.
    return [
        iq[:, :, r : r + 1].astype(mx.float32)
        @ bank[:, :, : ((first + r) // 4)].swapaxes(-1, -2)
        for r in range(rows)
    ]


def select(indexer, scores, first):
    return [indexer.aligned_row_mask(s, first + r) for r, s in enumerate(scores)]


def read(q, queries, keys, values, masks, scale):
    result = []
    for i, m in enumerate(masks):
        n = m.shape[-1]
        x = q.masked_decode_sdpa(
            queries[:, :, i : i + 1], keys[:, :, :n], values[:, :, :n], m, scale
        )
        if x is None:
            raise RuntimeError("Stock masked attention unavailable")
        result.append(x)
    return result


def raw_equal(mx, a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        raise RuntimeError("Changed sparse array metadata")
    return mx.array_equal(mx.view(a, mx.uint8), mx.view(b, mx.uint8))


def overlap(masks):
    """Count complete blocks only. Validate all four mask bits and the causal tail."""
    shared = unique = 0
    for layer in masks:
        rows = []
        for mask in layer:
            bits = mask.reshape(-1).tolist()
            end = len(bits) // 4 * 4
            if not all(bits[end:]) or not all(
                bits[p : p + 4] == [bits[p]] * 4 for p in range(0, end, 4)
            ):
                raise RuntimeError("Mask lost a tail or split a block")
            ids = {p for p in range(0, end, 4) if bits[p]}
            if len(ids) != 512:
                raise RuntimeError("Wrong selection count")
            rows.append(ids)
        shared += sum(len(a & b) for a, b in zip(rows[::2], rows[1::2]))
        unique += len(set.union(*rows))
    return [shared, unique]


class Trial:
    def __init__(self, q, core, mx, width):
        self.q, self.core, self.mx, self.width = q, core, mx, width
        self.banks = defaultdict(list)
        self.method = adapt(q, core, self.dispatch)
        self.layers = []

    @contextmanager
    def switch(self, arm, proof):
        cls = self.q.Qwen4ExpAttention
        original = cls._row_exact_masked_verify
        mask = self.q.decode_block_selection_mask
        attend = self.q.masked_decode_sdpa
        self.arm, self.proof = arm, proof
        self.layer = 0
        self.sinks = []
        self.matches = []

        def capture(*a, **kw):
            out = mask(*a, **kw)
            self.banks["score"].append(a[0])
            self.banks["select"].append(out)
            return out

        def record(*a, **kw):
            out = attend(*a, **kw)
            self.banks["read"].append(out)
            return out

        try:
            if arm != "stock":
                cls._row_exact_masked_verify = self.method
            elif proof:
                self.q.decode_block_selection_mask = capture
                self.q.masked_decode_sdpa = record
            yield
            if arm != "stock" and self.layer != 10:
                raise RuntimeError("Incomplete sparse coverage")
        finally:
            cls._row_exact_masked_verify = original
            self.q.decode_block_selection_mask = mask
            self.q.masked_decode_sdpa = attend

    def dispatch(self, indexer, iq, bank, query, key, value, scale):
        mx = self.mx
        w = self.width
        start = key.shape[2] - w + 1
        i = self.layer * w
        self.layer += 1
        if (
            query.shape[2] != w
            or iq.shape != (1, 4, w, 128)
            or bank.dtype != mx.float32
        ):
            raise RuntimeError("Unknown query layout")

        def prior(name):
            return self.banks[name][i : i + w]

        grouped = self.arm in ("group", "shared")
        if self.arm == "score":
            self.sinks.extend((iq, bank))
            scores = prior("score")
        else:
            scores = score(mx, iq, bank, start, w)
        if grouped:
            packed = packed_mask(self.core, scores, key)
            masks = (
                [packed[j : j + 1, :, :, : start + j] for j in range(w)]
                if self.proof
                else []
            )
            out = packed_attention(
                self.core, query, key, value, packed, scale, self.arm == "shared"
            )
            heads = [out[:, :, j : j + 1] for j in range(w)] if self.proof else []
            outputs = [out]
        else:
            if self.arm == "select":
                self.sinks.extend(scores)
                masks = prior("select")
            else:
                masks = select(indexer, scores, start)
            if self.arm == "read":
                self.sinks.extend([query, key, value, *masks])
                heads = prior("read")
            else:
                heads = read(self.q, query, key, value, masks, scale)
            outputs = heads
        if self.proof:
            for label, arrays in zip(
                ("score", "select", "read"), (scores, masks, heads)
            ):
                self.matches.extend(
                    raw_equal(mx, a, b)
                    for a, b in zip(arrays, prior(label), strict=True)
                )
            if self.arm == "mirror":
                self.layers.append((indexer, iq, bank, query, key, value, scale))
        return outputs

    def independent(self):
        mx = self.mx
        w = self.width
        masks = [self.banks["select"][i : i + w] for i in range(0, w * 10, w)]
        packed = [
            packed_mask(self.core, self.banks["score"][j * w : j * w + w], k)
            for j, (_, _, _, _, k, _, _) in enumerate(self.layers)
        ]
        mx.eval(packed, [list(layer[1:6]) for layer in self.layers])

        def block(label):
            out = []
            for i, (idx, iq, b, q, k, v, scale) in enumerate(self.layers):
                first = k.shape[2] - w + 1
                if label == "score":
                    out.extend(score(mx, iq, b, first, w))
                elif label == "select":
                    out.extend(
                        select(idx, self.banks["score"][i * w : i * w + w], first)
                    )
                elif label == "read":
                    out.extend(read(self.q, q, k, v, masks[i], scale))
                elif label == "group_select":
                    out.append(
                        packed_mask(
                            self.core, self.banks["score"][i * w : i * w + w], k
                        )
                    )
                else:
                    out.append(
                        packed_attention(
                            self.core, q, k, v, packed[i], scale, label == "shared_read"
                        )
                    )
            return out

        for name in STAGES:
            mx.eval(block(name))
        timings = []
        for rep, name in order(w, STAGES):
            mx.synchronize()
            t = clock()
            outputs = block(name)
            mx.eval(outputs)
            mx.synchronize()
            timings.append([rep, name, clock() - t])
            del outputs
        return overlap(masks), timings


def replay(bg, forward, q, core, model, inputs, source, kwargs):
    import mlx.core as mx

    w = inputs.shape[1]
    if (
        w not in (4, 8)
        or kwargs.get("n_confirmed") != 1
        or kwargs.get("capture_layer_ids")
    ):
        raise RuntimeError("Unexpected verifier input")
    trial = Trial(q, core, mx, w)
    base = position(source)
    accepted = w - 2

    def run(mode, proof):
        cache = copy_cache(source)
        mx.eval(inputs, [c.state for c in cache])
        mx.synchronize()
        with trial.switch(mode, proof):
            start = clock()
            first = forward(model, inputs, cache, **kwargs)
            mx.eval(first[0], first[1], trial.sinks)
            pivot = clock()
        if (
            position(cache) != base + w
            or not bg._chain_rollback(model, cache, accepted, w - 1, first[2])
            or position(cache) != base + accepted + 1
        ):
            raise RuntimeError("Bad partial commit")
        left = snapshot(mx, cache, first) if proof else []
        head = mx.argmax(first[0][:, accepted], axis=-1).astype(inputs.dtype)
        tail = mx.concatenate([head[:, None], inputs[:, 1:4]], axis=1)
        second = forward(model, tail, cache, **kwargs)
        mx.eval(second[0], second[1])
        mx.synchronize()
        end = clock()
        if (
            not bg._chain_rollback(model, cache, 3, 3, second[2])
            or position(cache) != base + accepted + 5
        ):
            raise RuntimeError("Bad dependent commit")
        if proof:
            return left + snapshot(mx, cache, second)
        return [pivot - start, end - pivot]

    reference = run("stock", True)
    if set(trial.banks) != {"score", "select", "read"} or any(
        len(v) != w * 10 or any(x is None for x in v) for v in trial.banks.values()
    ):
        raise RuntimeError("Incomplete reference capture")
    proof = []
    for label in ARMS[1:]:
        other = run(label, True)
        count = check(mx, reference, other)
        if len(trial.matches) != 30 * w or not mx.all(mx.stack(trial.matches)).item():
            raise RuntimeError("Scores, masks or sparse outputs differed in " + label)
        proof.append([label, count, len(trial.matches)])
        del other
    del reference
    common, ops = trial.independent()
    trial.layers.clear()
    times = [[rep, name, *run(name, False)] for rep, name in order(w, ARMS)]
    return dict(
        accepted=accepted, proof=proof, overlap=common, ops=ops, dependent=times
    )
