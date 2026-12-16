"""Copy cache state and keep model modules shared for isolated replays."""

import copy


def copy_cache(cache):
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
    return copy.deepcopy(cache, memo)
