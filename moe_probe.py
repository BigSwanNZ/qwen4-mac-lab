"""Replay real, independently materialized MoE inputs, never return probe output."""

import json
import random
import time
from functools import wraps
from pathlib import Path

OPTIONS = ("stock", "down2", "fold4", "both", "compiled")


def replay(batch, cycle):
    import mlx.core as mx
    from omlx.patches import qwen35_moe_routed_decode as m

    if len(batch) != 40 or any(x.shape != (1, 4, 2048) for _, x, _ in batch):
        raise RuntimeError("Unknown verifier graph")
    reference = [y for _, _, y in batch]
    mx.eval(reference, [x for _, x, _ in batch])
    old = m._DOWN_ROWS, m._TOPK_FOLD_MAX_ROWS, m._topk_folds
    folding = []

    def observed(plan, logits):
        use = old[2](plan, logits)
        folding.append(bool(use))
        return use

    def core(block):
        def invoke(x):
            return m.routed_verify_window(block, x).reshape(x.shape)

        return mx.compile(invoke)

    tries = []
    rng = random.Random(3931 + cycle)
    compiled = [core(layer) for layer, _, _ in batch]
    try:
        for repeat in range(-1, 7):
            order = list(OPTIONS)
            rng.shuffle(order)
            for label in order:
                m._DOWN_ROWS = 2 if label in ("both", "down2") else old[0]
                m._TOPK_FOLD_MAX_ROWS = 4 if label in ("both", "fold4") else old[1]
                m._topk_folds = observed if repeat < 0 else old[2]
                folding.clear()
                mx.synchronize()
                t = time.perf_counter_ns()
                if label == "compiled":
                    rows = [fn(x) for fn, (_, x, _) in zip(compiled, batch)]
                else:
                    rows = [
                        m.routed_verify_window(layer, x).reshape(x.shape)
                        for layer, x, _ in batch
                    ]
                mx.eval(rows)
                ms = (time.perf_counter_ns() - t) / 1e6
                if repeat < 0:
                    expected = label in ("fold4", "both")
                    if len(folding) != 40 or any(f != expected for f in folding):
                        raise RuntimeError(
                            f"Unexpected router dispatch for {label}: {sum(folding)}/{len(folding)}"
                        )
                passed = mx.all(
                    mx.stack([mx.array_equal(x, y) for x, y in zip(rows, reference)])
                ).item()
                if not passed:
                    raise RuntimeError("Changed expert output: " + label)
                if repeat >= 0:
                    tries.append([label, repeat, ms])
    finally:
        m._DOWN_ROWS, m._TOPK_FOLD_MAX_ROWS, m._topk_folds = old
    with open("moe-results", "a") as out:
        print(
            json.dumps(
                dict(cycle=cycle, layers=len(batch), exact=True, measurements=tries)
            ),
            file=out,
        )


def install():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    ordinary = bg._run_verify_cycle_chain

    @wraps(ordinary)
    def capture(g, s, *a, **kw):
        cycle = int(s.stats.cycles)
        marker = Path("probe-moe")
        if int(s.drafts.size) != 3 or not marker.exists():
            return ordinary(g, s, *a, **kw)
        probe = replay
        trial = marker.read_text()
        if trial.startswith("reuse-"):
            from reuse_probe import STARTS, replay as probe

            i = getattr(s, "_lab_reuse_count", 0)
            if i >= len(STARTS) or cycle < STARTS[i] or s.copy_drafts:
                return ordinary(g, s, *a, **kw)
            s._lab_reuse_count = i + 1
        elif cycle not in (3, 11, 23):
            return ordinary(g, s, *a, **kw)
        from mlx_vlm.models.qwen4_exp import language as q

        cls = q._Qwen4Verifier
        original = cls._feed_forward
        local = cls.__dict__.get("_feed_forward")
        work = []

        def observe(self, layer, x):
            y = original(self, layer, x)
            if x.shape[1] == 4 and hasattr(layer, "switch_mlp"):
                work.append((layer, x, y))
            return y

        cls._feed_forward = observe
        try:
            result = ordinary(g, s, *a, **kw)
        finally:
            if local is None:
                del cls._feed_forward
            else:
                cls._feed_forward = local
        if trial.startswith("reuse-"):
            probe(work, cycle, int(trial.split("-")[1]))
        else:
            probe(work, cycle)
        return result

    bg._run_verify_cycle_chain = capture
