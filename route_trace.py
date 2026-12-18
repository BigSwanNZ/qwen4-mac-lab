"""Measure routed expert reuse inside a verifier window. Never log expert IDs."""

from collections import defaultdict
from functools import wraps

FIELDS = (
    "calls",
    "slots",
    "pairs",
    "unique",
    "retained",
    "bytes",
    "pair_bytes",
    "unique_bytes",
    "retained_bytes",
)


def layer_counts(ids, width, accepted, size):
    """Count packed expert bytes with a row, adjacent pair or window as reuse scope."""
    if (
        len(ids) != width + 1
        or not 0 <= accepted <= width
        or size <= 0
        or any(
            len(row) != 8 or len(set(row)) != 8 or min(row) < 0 or max(row) >= 256
            for row in ids
        )
    ):
        raise ValueError("Unexpected routing layout")
    slots = len(ids) * 8
    pairs = sum(len(set().union(*ids[i : i + 2])) for i in range(0, len(ids), 2))
    unique = len(set().union(*ids))
    retained = len(set().union(*ids[: accepted + 1]))
    return (
        1,
        slots,
        pairs,
        unique,
        retained,
        slots * size,
        pairs * size,
        unique * size,
        retained * size,
    )


class RouteCounts:
    def __init__(self):
        from omlx.patches import qwen35_moe_routed_decode as routed

        self.active = None
        original = routed._window_down

        @wraps(original)
        def capture(plan, h, indices, scores):
            result = original(plan, h, indices, scores)
            if self.active is not None:
                self.active.append((plan, indices))
            return result

        routed._window_down = capture

    def begin(self):
        self.active = []

    def finish(self, stats, source, width, accepted):
        calls, self.active = self.active, None
        if len(calls) != 40 or len({id(plan) for plan, _ in calls}) != 40:
            raise RuntimeError("Expected 40 distinct routed layers")
        if not hasattr(stats, "_lab_routes"):
            stats._lab_routes = defaultdict(lambda: [0] * len(FIELDS))
        totals = stats._lab_routes[f"{source}/{width}"]
        for plan, indices in calls:
            # Each operand can be a one-expert view backed by a full weight array.
            operands = (*plan.gate_up_operands, *plan.down_operands)
            if len(operands) != 6 or any(a.shape[0] not in (1, 256) for a in operands):
                raise RuntimeError("Unknown gate/up/down operands")
            size = sum(a.nbytes // a.shape[0] for a in operands)
            counts = layer_counts(indices.tolist(), width, accepted, size)
            for i, value in enumerate(counts):
                totals[i] += value
