"""Price exact precomputed MoE intermediates only on disposable target replays."""

from contextlib import contextmanager
import random
from time import perf_counter_ns as clock

from branch_replay import SITES, forward, rollback
from gdn_probe import check, position, snapshot
from replay_cache import copy_cache

ARMS = ("bare", "mirror", "router", "gate", "down", "experts", "ffn")


def schedule(site):
    labels = list(ARMS)
    random.Random(93171 + site).shuffle(labels)
    for i in range(len(labels)):
        yield from labels[i:] + labels[:i]


@contextmanager
def hooks(q, m, mx, bank, arm, proof):
    """Preserve all live predecessors of a saved value in the lazy graph."""
    cls = q._Qwen4Verifier
    ff, routed, down = cls._feed_forward, m.routed_window, m._window_down
    local = cls.__dict__.get("_feed_forward")
    visited = []
    matches = []

    def test(a, b):
        if a.dtype != b.dtype or a.shape != b.shape:
            raise RuntimeError("Changed expert layout")
        matches.append(mx.array_equal(mx.view(a, mx.uint8), mx.view(b, mx.uint8)))

    def feed(self, layer, x):
        if x.shape != (1, 4, 2048) or not hasattr(layer, "switch_mlp"):
            raise RuntimeError("Unexpected verifier layout")
        i = len(visited)
        if arm == "capture":
            bank.append(dict(layer=layer, x=x))
        row = bank[i]
        if layer is not row["layer"]:
            raise RuntimeError("Layer order changed")
        visited.append([0, 0])
        if arm == "ffn":
            out = mx.depends(row["out"], x)
        else:
            out = ff(self, layer, x)
        if arm == "capture":
            row["out"] = out
        elif proof:
            test(x, row["x"])
            test(out, row["out"])
        return out

    def route(plan, x, ids, scores):
        row = bank[len(visited) - 1]
        visited[-1][0] += 1
        if arm == "capture":
            row.update(plan=plan, ids=ids, scores=scores)
        elif plan is not row["plan"]:
            raise RuntimeError("Routed plan changed")
        elif proof:
            test(ids, row["ids"])
            test(scores, row["scores"])
        if arm == "experts":
            return mx.depends(row["y"], [x, ids, scores])
        if arm == "gate":
            h = mx.depends(row["hidden"], [x, ids])
            return down(plan, h, ids, scores)
        return routed(plan, x, ids, scores)

    def project(plan, h, ids, scores):
        row = bank[len(visited) - 1]
        visited[-1][1] += 1
        if arm == "down":
            y = mx.depends(row["y"], [h, ids, scores])
        else:
            y = down(plan, h, ids, scores)
        if arm == "capture":
            row.update(hidden=h, y=y)
        elif proof:
            test(h, row["hidden"])
        return y

    def with_route(self, layer, x):
        # Skip only selection. Keep gate/up, shared expert, down and combination.
        row = bank[len(visited)]
        if layer is not row["layer"] or x.shape != (1, 4, 2048):
            raise RuntimeError("Changed layer or rows")
        visited.append([0, 0])
        ids, scores = mx.depends([row["ids"], row["scores"]], x)
        out = route(row["plan"], x.reshape(4, 2048), ids, scores).reshape(x.shape)
        if proof:
            test(x, row["x"])
            test(out, row["out"])
        return out

    if arm == "bare":
        yield matches
        return
    try:
        cls._feed_forward = with_route if arm == "router" else feed
        m.routed_window = route
        m._window_down = project
        yield matches
        expected = [int(arm != "ffn"), int(arm not in ("ffn", "gate", "experts"))]
        if visited != [expected] * 40:
            raise RuntimeError("Incomplete MoE intervention")
    finally:
        if local is None:
            del cls._feed_forward
        else:
            cls._feed_forward = local
        m.routed_window = routed
        m._window_down = down


def measure(bg, batch, state, site):
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language as q
    from omlx.patches import qwen35_moe_routed_decode as m

    if site not in SITES or state.copy_drafts:
        return {}
    if state.drafts.size != 3:
        raise RuntimeError("Unexpected depth")
    source, model = batch.prompt_cache, batch.model
    base = position(source)
    inputs = mx.concatenate([state.next_main, state.drafts])[None, :]
    bank = []

    def run(arm, proof):
        cache = copy_cache(source)
        mx.eval(inputs, [c.state for c in cache])
        mx.synchronize()
        with hooks(q, m, mx, bank, arm, proof) as matches:
            start = clock()
            first = forward(bg, model, inputs, cache)
            built = clock()
            mx.eval(first[0], first[1])
            mid = clock()
        rollback(bg, model, cache, first, base, 4, 1)
        if proof:
            left = snapshot(mx, cache, first)
        next_id = bg._greedy_targets(bg._logprobs(first[0][:, 1])).astype(inputs.dtype)
        following = mx.concatenate([next_id[:, None], inputs[:, 1:]], axis=1)
        other = forward(bg, model, following, cache)
        mx.eval(other[0], other[1])
        rollback(bg, model, cache, other, base + 2, 4, 3)
        mx.synchronize()
        end = clock()
        if proof:
            if matches and not mx.all(mx.stack(matches)).item():
                raise RuntimeError("Changed expert activation")
            return left + snapshot(mx, cache, other), len(matches)
        return [built - start, mid - built, end - mid]

    ref, _ = run("bare", True)
    capture, _ = run("capture", True)
    check(mx, ref, capture)
    del capture
    if len(bank) != 40 or len({id(r["plan"]) for r in bank}) != 40:
        raise RuntimeError("Missing plan")
    mx.eval([r[k] for r in bank for k in ("x", "out", "hidden", "ids", "scores", "y")])
    proof = []
    for arm in ARMS[1:]:
        arrays, count = run(arm, True)
        proof.append([check(mx, ref, arrays), count])
        del arrays
    del ref
    times = [run(arm, False) for arm in schedule(site)]
    if position(source) != base:
        raise RuntimeError("Source cache moved")
    return dict(site=site, proof=proof, times=times)
