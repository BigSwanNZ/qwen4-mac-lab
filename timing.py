"""Only load inside the disposable profiling service. Never return a replay as a real answer."""

import json
import traceback
import time
import copy
import random
import collections
import pathlib
import mlx.core as mx
from omlx.patches.mlx_lm_mtp import batch_generator as bg

clock = time.perf_counter_ns
original = bg._call_backbone_captured
draft = bg._chain_next_drafts
chain = bg._run_verify_cycle_chain
active = None
modefile = pathlib.Path("measure")


def write(data):
    with open("measured.jsonl", "a") as f:
        print(json.dumps(data), file=f)


def observe(g, s, *args, **kw):
    global active
    if not modefile.exists():
        return chain(g, s, *args, **kw)
    mode = modefile.read_text().strip()
    active = {
        "uid": int(s.uid),
        "i": int(s.stats.cycles),
        "depth": int(s.drafts.size),
        "mode": mode,
    }
    mx.eval(s.drafts)
    t = clock()
    try:
        return chain(g, s, *args, **kw)
    finally:
        active["ms"] = (clock() - t) / 1e6
        write(active)
        active = None


def draft_timed(g, s, *args, **kw):
    if active is None:
        return draft(g, s, *args, **kw)
    t = clock()
    res = draft(g, s, *args, **kw)
    mx.eval(s.drafts)
    active["head"] = (clock() - t) / 1e6
    return res


def measure(m, inputs, cache, *args, **kw):
    if active is None:
        return original(m, inputs, cache, *args, **kw)
    if (
        active["mode"] == "ablate"
        and active["i"] in (7, 23, 37, 61)
        and inputs.shape[1] == 4
    ):
        try:
            replay(m, inputs, cache, *args, **kw)
        except Exception:
            traceback.print_exc()
            modefile.unlink(missing_ok=True)
    t = clock()
    r = original(m, inputs, cache, *args, **kw)
    mx.eval(r[0], r[1])
    active["verify"] = (clock() - t) / 1e6
    return r


def replay(m, inputs, cache, *args, **kw):
    from mlx_vlm.models.qwen4_exp import language as q

    patches = [
        (q._Qwen4Verifier, "_feed_forward", "moe", 2),
        (q._Qwen4Verifier, "_gated_delta", "gdn", 2),
        (q.Qwen4ExpGatedResidual, "__call__", "hc", 1),
        (q.Qwen4ExpAttention, "__call__", "qsa", 1),
    ]
    bank = {}
    sinks = []
    saved = []
    rows = []
    selecting = "record"

    def substitute(func, label, pos):
        def hook(*a, **kwargs):
            key = (label, id(a[pos - 1]))
            if selecting == label:
                sinks.append(a[pos])
                if kwargs.get("write") is not None:
                    sinks.extend(kwargs["write"])
                return bank[key]
            v = func(*a, **kwargs)
            if selecting == "record":
                bank[key] = v
            return v

        return hook

    try:
        for cls, key, tag, pos in patches:
            saved.append((cls, key, cls.__dict__.get(key)))
            setattr(cls, key, substitute(getattr(cls, key), tag, pos))
        rng = random.Random(1823 + active["i"])
        tests = ["record"]
        for i in range(5):
            xs = ["full", "moe", "gdn", "qsa", "hc", "full"]
            rng.shuffle(xs)
            tests.extend(xs)
        for selecting in tests:
            sinks.clear()
            from mlx import nn

            memo = {}
            seen = set()

            def share(v):
                if id(v) in seen:
                    return
                seen.add(id(v))
                if isinstance(v, nn.Module) or callable(v):
                    memo[id(v)] = v
                elif isinstance(v, (list, tuple, dict)):
                    for w in v.values() if isinstance(v, dict) else v:
                        share(w)
                elif hasattr(v, "__dict__"):
                    share(v.__dict__)

            share(cache)
            cc = copy.deepcopy(cache, memo)
            mx.eval(inputs, [c.state for c in cc])
            mx.synchronize()
            t = clock()
            r = original(m, inputs, cc, *args, **kw)
            mx.eval(r[0], r[1], sinks)
            dur = (clock() - t) / 1e6
            if selecting == "record":
                ref = r[:2]
                active["counts"] = dict(collections.Counter(x[0] for x in bank))
            else:
                same = bool(
                    mx.array_equal(r[0], ref[0]).item()
                    and mx.array_equal(r[1], ref[1]).item()
                )
                rows.append([selecting, dur, same, len(sinks)])
            del r, cc
        active["replay"] = rows
    finally:
        for cls, key, attr in saved:
            if attr is None:
                delattr(cls, key)
            else:
                setattr(cls, key, attr)


bg._run_verify_cycle_chain = observe
bg._chain_next_drafts = draft_timed
bg._call_backbone_captured = measure
