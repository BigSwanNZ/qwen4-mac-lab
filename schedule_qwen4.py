"""Single-request Qwen4 Lightning MTP depth experiment for oMLX, running in memory.
Import only in a disposable Qwen4-only worker with fixed depth 3.
Retains the engine's draft sampler, target verifier, cache commits and copy paths.
"""

from functools import wraps


# Approximate verification + drafting cost per depth. Entries are experimental.
# tuple: millisecond costs, retention of old counts, initial depth, stickiness.
POLICIES = {
    "balanced": ((11.0, 13.25, 16.0), 0.96, 2, 0.016),
    "fast-start": ((11.0, 13.25, 16.0), 0.96, 3, 0.016),
    "short-memory": ((11.0, 13.25, 16.0), 0.90, 2, 0.016),
    "long-memory": ((11.0, 13.25, 16.0), 0.985, 2, 0.016),
    "prefer-deep": ((11.0, 13.25, 15.5), 0.96, 3, 0.016),
    "prefer-shallow": ((11.0, 13.5, 16.4), 0.96, 2, 0.016),
    "less-switching": ((11.0, 13.25, 16.0), 0.96, 3, 0.04),
    "responsive": ((11.0, 13.25, 16.0), 0.90, 3, 0),
}


class DraftChoice:
    # First-pass M3 Ultra cycle times in milliseconds, rounded across tasks.

    def __init__(self, policy="balanced"):
        self.seen = [0] * 3
        self.hits = [0] * 3
        self.n = [0.0] * 3
        self.y = [0.0] * 3
        self.cycle, self.retention, self.last, self.stickiness = POLICIES[policy]

    def choose(self, stats):
        if not stats.depth_drafted:
            return self.last
        for j, (n, y) in enumerate(
            zip(stats.depth_drafted[:3], stats.depth_accepted[:3])
        ):
            self.n[j] = self.n[j] * self.retention + n - self.seen[j]
            self.y[j] = self.y[j] * self.retention + y - self.hits[j]
            self.seen[j] = n
            self.hits[j] = y
        # Smooth sparse deeper observations towards the shallower conditional rate.
        p1 = (self.y[0] + 3) / (self.n[0] + 4)
        p2 = (self.y[1] + 6 * p1) / (self.n[1] + 6)
        p3 = (self.y[2] + 6 * p2) / (self.n[2] + 6)
        gain = 1.0
        prefix = 1.0
        scores = []
        for i, p in enumerate((p1, p2, p3), 1):
            prefix *= p
            gain += prefix
            scores.append(
                gain
                / self.cycle[i - 1]
                * (1 + self.stickiness if i == self.last else 1)
            )
        self.last = 1 + scores.index(max(scores))
        return self.last


def install(name="balanced"):
    import omlx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    if omlx.__version__ not in ("0.8.5", "0.8.6rc2"):
        raise RuntimeError("Unsupported oMLX release")
    original = bg._chain_next_drafts
    if getattr(original, "_m3_trial", False):
        return

    @wraps(original)
    def choose(
        batch,
        state,
        hidden_rows,
        committed,
        prev_buf,
        depth=None,
        *,
        prepared_block=None,
    ):
        if (
            depth is None
            and prepared_block is None
            and state.depth == 3
            and state.controller is None
            and len(batch.uids) == 1
            and getattr(state, "depth_sizer", None) is None
            and bg._row_exact_verify(batch.model)
            and bg._drafter_for(batch.model) is None
            and bg._cluster_mtp(batch.model) is None
        ):
            policy = getattr(state, "_m3_policy", None)
            if policy is None:
                policy = state._m3_policy = DraftChoice(name)
                print("Q4_LAB_SCHEDULER_ACTIVE=" + name, flush=True)
            depth = policy.choose(state.stats)
        return original(
            batch,
            state,
            hidden_rows,
            committed,
            prev_buf,
            depth=depth,
            prepared_block=prepared_block,
        )

    choose._m3_trial = True
    bg._chain_next_drafts = choose
