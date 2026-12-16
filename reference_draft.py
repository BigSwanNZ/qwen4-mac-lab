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


def install(adapt=False):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    native = bg._context_copy_drafts
    session = {"key": None, "ids": [], "index": None}

    @wraps(native)
    def candidate(g, state, committed, block=None):
        regular = native(g, state, committed, block)
        if block is not None or not bg._is_greedy(g) or len(g.tokens) != 1:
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
        room = g.max_tokens[0] - g._num_tokens[0] - len(committed) - 1
        span = session["index"].propose(
            state._lab_tail, room, state.context_copy.wide_window
        )
        if len(span) <= len(regular):
            return regular
        print("LAB_REFERENCE_LENGTH=" + str(len(span)), flush=True)
        if not getattr(state, "_lab_hit", False):
            print("LAB_REFERENCE_USED", flush=True)
            state._lab_hit = True
        return span

    bg._context_copy_drafts = candidate
