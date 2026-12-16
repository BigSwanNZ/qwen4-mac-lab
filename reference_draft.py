"""Speculative reference spans for a single, explicitly seeded local trial.

Only the isolated local worker reads the batch control file. The seed is a
different request in the same series. Never arm this extension on a shared
service. It modifies draft ids only, never the main-model scores or tokens.
"""

from collections import defaultdict
from functools import wraps
from pathlib import Path


class Reference:
    """An immutable index of six-token anchors from one previous output."""

    anchor = 6

    def __init__(self, ids):
        self.tokens = tuple(ids[:8192])
        self.ends = defaultdict(list)
        for end in range(self.anchor, len(self.tokens)):
            self.ends[self.tokens[end - self.anchor : end]].append(end)

    def propose(self, suffix, room, wide):
        if len(suffix) < self.anchor or room < 3:
            return []
        ends = self.ends.get(tuple(suffix[-self.anchor :]))
        if not ends:
            return []
        best, pos = 0, 0
        for end in reversed(ends[-16:]):
            n = self.anchor
            while (
                n < min(len(suffix), end, 48)
                and suffix[-n - 1] == self.tokens[end - n - 1]
            ):
                n += 1
            if n > best:
                best, pos = n, end
        # A short match is often punctuation or a repeated key. Long runs
        # justify a wider speculation, which costs more on rejection.
        cap = 15 if wide and best >= 19 else 7
        span = self.tokens[pos : pos + min(room, cap)]
        return list(span) if len(span) >= 3 else []


def remap(seed, before, after):
    """Apply small, unambiguous prompt edits to a copy of the draft only.

    Non-replacements, large diffs and ambiguous mappings disable lookups.
    This deliberately avoids trying to predict responses to data tables.
    """
    from difflib import SequenceMatcher

    if not before or not after or max(len(before), len(after)) > 2048:
        return ()
    edits = {}
    for op, a, b, c, d in SequenceMatcher(
        None, before, after, autojunk=False
    ).get_opcodes():
        if op == "equal":
            continue
        if op != "replace" or max(b - a, d - c) > 6:
            return ()
        key = tuple(before[a:b])
        new = tuple(after[c:d])
        if len(edits) >= 6 or edits.setdefault(key, new) != new:
            return ()
    if not edits:
        return tuple(seed)
    result = []
    source = tuple(seed)
    keys = sorted(edits, key=len, reverse=True)
    i = 0
    while i < len(source):
        for key in keys:
            if source[i : i + len(key)] == key:
                result.extend(edits[key])
                i += len(key)
                break
        else:
            result.append(source[i])
            i += 1
    return tuple(result[:8192])


GATE_ID = "six-45-192-v1"


class WindowGate:
    """Pause only the extra reference source. Count completed copies only."""

    def __init__(self):
        self.pending = None
        self.samples = self.drafted = self.accepted = 0
        self.remaining = self.cutoffs = 0

    def arm(self, stats, width):
        self.pending = stats.copy_drafted, stats.copy_accepted, width

    def advance(self, stats, committed):
        # The runtime may discard a proposed span at a cache boundary.
        # Count its trials only if the next verifier consumed that copy.
        self.remaining = max(0, self.remaining - committed)
        if self.pending is None:
            return
        before, hits, width = self.pending
        self.pending = None
        used = stats.copy_drafted - before
        accepted = stats.copy_accepted - hits
        if used == 0 and accepted == 0:
            return
        if used != width or not 0 <= accepted <= used or accepted + 1 != committed:
            raise ValueError("Inconsistent copy accounting")
        self.samples += 1
        self.drafted += used
        self.accepted += accepted
        if self.samples == 6:
            if 20 * self.accepted < 9 * self.drafted:
                self.remaining = 192
                self.cutoffs += 1
            self.samples = self.drafted = self.accepted = 0


def install(adapt=False, gate=False):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    native = bg._context_copy_drafts
    session = {"key": None, "ids": [], "index": None}

    @wraps(native)
    def candidate(g, state, committed, block=None):
        regular = native(g, state, committed, block)
        if block is not None or len(g.tokens) != 1:
            return regular
        if not bg._is_greedy(g):
            if (
                gate
                and session["key"] == "sample"
                and session["ids"]
                and not getattr(state, "_lab_bypass", False)
            ):
                print("LAB_SAMPLE_BYPASS", flush=True)
                state._lab_bypass = True
            return regular
        if not hasattr(state, "_lab_reference"):
            path = Path("reference-mode")
            mode = path.read_text().strip() if path.exists() else ""
            state._lab_reference = mode
            state._lab_tail = []
            if mode.startswith("seed-"):
                session.update(
                    key=mode[5:],
                    ids=[],
                    index=None,
                    prompt=tuple(g.tokens[0][:2049]) if adapt else (),
                )
            elif mode.startswith("read-") and session["key"] == mode[5:]:
                if adapt:
                    remapped = remap(session["ids"], session["prompt"], g.tokens[0])
                    session["index"] = Reference(remapped)
                    print("LAB_EDIT=" + ("active" if remapped else "skip"), flush=True)
                elif session["index"] is None:
                    session["index"] = Reference(session["ids"])
                if gate:
                    state._lab_gate = WindowGate()
                    print("LAB_GATE_READY=" + GATE_ID, flush=True)
                print("LAB_REFERENCE_READY=" + mode[5:], flush=True)
            else:
                session.update(key=None, ids=[], index=None)
                state._lab_reference = ""
        mode = state._lab_reference
        if not mode:
            return regular
        if mode.startswith("seed-"):
            if mode[5:] == session["key"] and len(session["ids"]) < 8192:
                session["ids"].extend(committed)
            return regular
        if session["key"] != mode[5:] or session["index"] is None:
            return regular
        state._lab_tail = (state._lab_tail + list(committed))[-48:]
        if gate:
            control = state._lab_gate
            before = control.cutoffs
            control.advance(state.stats, len(committed))
            if control.cutoffs > before:
                print("LAB_REF_PAUSE", flush=True)
            if control.remaining:
                return regular
        room = g.max_tokens[0] - g._num_tokens[0] - len(committed) - 1
        span = session["index"].propose(
            state._lab_tail, room, state.context_copy.wide_window
        )
        if len(span) <= len(regular):
            return regular
        if gate:
            control.arm(state.stats, len(span))
        state._lab_reference_width = len(span)
        print("LAB_REFERENCE_LENGTH=" + str(len(span)), flush=True)
        if not getattr(state, "_lab_hit", False):
            print("LAB_REFERENCE_USED", flush=True)
            state._lab_hit = True
        return span

    bg._context_copy_drafts = candidate
