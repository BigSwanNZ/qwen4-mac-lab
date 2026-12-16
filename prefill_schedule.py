"""An isolated native wide-step trial plus a separate prefill integrity pass."""

from functools import wraps
from pathlib import Path
import hashlib
import json


def install(wide, proof, boundary=False):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    if wide:
        from omlx import scheduler
        from omlx.settings import get_system_memory

        original = scheduler.Scheduler._detect_qwen4_wide_prefill_step

        @wraps(original)
        def trial(self):
            default = original(self)
            model_type = getattr(self.model, "model_type", "") or getattr(
                getattr(self.model, "config", None), "model_type", ""
            )
            if (
                not default
                and self._qwen35_prefill_floor == 4096
                and scheduler.is_qwen4_exp_model_type(str(model_type))
                and get_system_memory() >= 128 * 1024**3
                and scheduler._QWEN4_WIDE_PREFILL_STEP == 8192
            ):
                return 8192
            raise RuntimeError("Ineligible scheduler for the pinned wide-step trial")

        scheduler.Scheduler._detect_qwen4_wide_prefill_step = trial

    verify = bg._run_verify_cycle_chain

    @wraps(verify)
    def start(*args, **kwargs):
        bg._run_verify_cycle_chain = verify
        from mlx_vlm.models.qwen4_exp import language as q

        if proof:
            observe(q)
            if boundary:
                inspect_boundary(q)
        else:
            # Count actual model submissions after scheduler clamping.
            forward = q.Qwen4ExpModel.__call__

            @wraps(forward)
            def count(model, inputs, *a, **kw):
                if inputs is not None and inputs.shape[1] > 16:
                    print("LAB_PREFILL_SIZE=" + str(inputs.shape[1]), flush=True)
                return forward(model, inputs, *a, **kw)

            q.Qwen4ExpModel.__call__ = count
        return verify(*args, **kwargs)

    bg._run_verify_cycle_chain = start


def rollback(mx, cache):
    """Remove three rows on a disposable copy and restore the exact same tail."""
    keys, values, index, positions = cache.state
    clone = cache.extract(0)
    end = cache.offset
    if clone.trim(3) != 3 or (clone.offset, clone._index_offset) != (end - 3, end - 3):
        raise RuntimeError("Unexpected rollback offsets")
    clone.update_and_fetch(keys[..., -3:, :], values[..., -3:, :])
    clone.update_indexer(index[:, -3:], positions[..., -3:])
    if (clone.offset, clone._index_offset) != (end, end):
        raise RuntimeError("Unexpected restored offsets")
    checks = [
        mx.array_equal(x, y) for x, y in zip(clone.state, cache.state, strict=True)
    ]
    if len(checks) != 4 or not mx.all(mx.stack(checks)).item():
        raise RuntimeError("QSA cache did not round-trip")


def observe(q):
    import mlx.core as mx
    import numpy as np

    original = q.Qwen4ExpAttention.__call__
    ids = {}
    digests = {}

    @wraps(original)
    def proof(layer, x, *args, **kwargs):
        if x.shape[1] <= 16 or not Path("prefill-on").is_file():
            return original(layer, x, *args, **kwargs)
        cache = kwargs.get("cache", args[1] if len(args) > 1 else None)
        begin = cache.offset
        before = cache._index_offset
        output = original(layer, x, *args, **kwargs)
        stop = cache.offset
        key = ids.setdefault(id(layer), len(ids))
        if begin == 0:
            digests[key] = hashlib.sha256()
        if begin != before or stop != begin + x.shape[1] or stop != cache._index_offset:
            raise RuntimeError("QSA cache drift")
        # Fold full contiguous row bytes in prompt order, independent of splits.
        mx.eval(output)
        if output.dtype not in (mx.bfloat16, mx.float16):
            raise RuntimeError("Unknown output type")
        digests[key].update(np.asarray(mx.contiguous(output).view(mx.uint16)).tobytes())
        record = dict(
            layer=key,
            before=begin,
            rows=x.shape[1],
            after=stop,
            index=cache._index_offset,
            digest=digests[key].hexdigest(),
            rollback=False,
        )
        if stop == 16384:
            rollback(mx, cache)
            record["rollback"] = True
        with open("prefill-log", "a") as f:
            print(json.dumps(record), file=f)
        return output

    q.Qwen4ExpAttention.__call__ = proof


def inspect_boundary(q):
    """Compare the first two 4K regions before and after each of eight sublayers."""
    import mlx.core as mx
    import numpy as np

    def digest(x):
        if x.shape != (1, 4096, 2048) or x.dtype not in (mx.float16, mx.bfloat16):
            raise RuntimeError("Unexpected activation layout")
        return hashlib.sha256(
            np.asarray(mx.contiguous(x).view(mx.uint16)).tobytes()
        ).hexdigest()

    def wrap(cls, name, count):
        original = cls.__call__
        seen = {}

        @wraps(original)
        def observed(layer, x, *args, **kwargs):
            out = original(layer, x, *args, **kwargs)
            if x.shape[1] not in (4096, 8192) or not Path("prefill-on").exists():
                return out
            slot, offset = seen.setdefault(id(layer), (len(seen), 0))
            if slot < count and offset < 8192:
                mx.eval(x, out)
                with open("boundary-log", "a") as f:
                    for start in range(0, x.shape[1], 4096):
                        record = dict(
                            stage=name,
                            ordinal=slot,
                            begin=offset + start,
                            before=digest(x[:, start : start + 4096]),
                            after=digest(out[:, start : start + 4096]),
                        )
                        print(json.dumps(record), file=f)
            seen[id(layer)] = slot, offset + x.shape[1]
            return out

        cls.__call__ = observed

    wrap(q.Qwen4ExpGatedDeltaNet, "gdn", 3)
    wrap(q.Qwen3_5MoeSparseMoeBlock, "experts", 4)
    wrap(q.Qwen4ExpAttention, "qsa", 1)
