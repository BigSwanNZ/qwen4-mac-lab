"""Attribute cold prefill at the original step size, including the primed MTP head."""

from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path
import sys
from time import perf_counter_ns as clock

PHASES = ("gdn", "experts", "hc", "qsa", "ple")
INNER = ("scores", "select", "read")


def plan():
    import hc_cases
    from cases import cold_document

    task, _, expected = list(hc_cases.jobs())[-1]
    long, lines = cold_document(1316)
    for rep, mode in enumerate(("plain", "chunk", "split")):
        tasks = [(task, expected), (long, lines)]
        for case, answer in tasks if rep != 1 else tasks[::-1]:
            yield case, answer, rep, mode


def install():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    verify = bg._run_verify_cycle_chain

    @wraps(verify)
    def start(*args, **kwargs):
        bg._run_verify_cycle_chain = verify
        attach()
        return verify(*args, **kwargs)

    bg._run_verify_cycle_chain = start


def attach():
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language as q

    core = sys.modules[q.contiguous_causal_gathered_qsa.__module__]
    current = ContextVar("prefill_map", default=None)
    profile = ContextVar("split_prefill", default=False)
    stage = ContextVar("prefill_phase", default=None)
    marker = Path("map-mode")

    def barrier(xs):
        mx.eval([x for x in xs if isinstance(x, mx.array)])
        mx.synchronize()

    def outer(cls, kind):
        old = cls.__call__

        @wraps(old)
        def submit(module, x, *args, **kw):
            if x is None or x.shape[1] <= 16 or not marker.exists():
                return old(module, x, *args, **kw)
            mode = marker.read_text()
            if mode == "plain":
                return old(module, x, *args, **kw)
            # Priming runs inside the target call. Scope its layers separately,
            # leaving the outer clock inclusive of the inner draft clock.
            parent = current.get()
            if (kind == "draft") != (parent is not None) or (
                parent is not None and parent["kind"] != "target"
            ):
                raise RuntimeError("Unexpected priming order")
            rec = dict(kind=kind, rows=x.shape[1], ops={})
            tok = current.set(rec)
            flag = profile.set(mode == "split")
            try:
                barrier([x])
                start = clock()
                out = old(module, x, *args, **kw)
                sent = clock()
                barrier(out if isinstance(out, tuple) else [out])
                rec.update(host=sent - start, elapsed=clock() - start)
            finally:
                current.reset(tok)
                profile.reset(flag)
            with open("map-results", "a") as log:
                print(json.dumps(rec, allow_nan=False), file=log)
            return out

        cls.__call__ = submit

    def monitor(obj, key, label):
        fn = getattr(obj, key)

        @wraps(fn)
        def invoke(*args, **kw):
            rec = current.get()
            parent = stage.get()
            if (
                rec is None
                or not profile.get()
                or parent != ("qsa" if label in INNER else None)
            ):
                return fn(*args, **kw)
            token = stage.set(label)
            try:
                barrier([*args, *kw.values()])
                start = clock()
                y = fn(*args, **kw)
                barrier(y if isinstance(y, tuple) else [y])
                elapsed = clock() - start
                if y is None:
                    raise RuntimeError("Unexpected prefill fallback")
                stat = rec["ops"].setdefault(label, [0, 0])
                stat[0] += 1
                stat[1] += elapsed
                return y
            finally:
                stage.reset(token)

        setattr(obj, key, invoke)

    outer(q.Qwen4ExpModel, "target")
    outer(q.Qwen4ExpMTPModule, "draft")
    for cls, label in zip(
        (
            q.Qwen4ExpGatedDeltaNet,
            q.Qwen3_5MoeSparseMoeBlock,
            q.Qwen4ExpGatedResidual,
            q.Qwen4ExpAttention,
            q.Qwen4ExpPLELayer,
        ),
        PHASES,
        strict=True,
    ):
        monitor(cls, "__call__", label)
    for key, label in zip(
        (
            "_native_indexer_scores",
            "_native_topk_indices",
            "_native_sparse_gqa_attention",
        ),
        INNER,
        strict=True,
    ):
        monitor(core, key, label)
