"""Guard one isolated experiment with the same lock as the legacy sweep."""

import argparse
import fcntl
import os
from pathlib import Path
import sys

import sweep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state-dir", required=True, type=Path)
    p.add_argument("args", nargs=argparse.REMAINDER)
    opts = p.parse_args()
    args = opts.args
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        p.error("Use -- followed by benchmark.py options")
    os.umask(0o077)
    opts.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    # The descriptor stays held through exec and is not sent to child servers.
    with (opts.state_dir / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("deferred: another trial is active", file=sys.stderr)
            return 75
        variants = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        variants.add_argument("--variants", default="")
        variants.add_argument("--suite", default="smoke")
        known, _ = variants.parse_known_args(args)
        defaults = {
            "screen": 4,
            "bucketlive": 4,
            "routepair": 4,
            "routecheck": 3,
            "routecold": 3,
        }
        count = len(known.variants) or defaults.get(known.suite, 2)
        if reason := sweep.guard(extra_workers=max(0, count - 2)):
            print("deferred:", reason, file=sys.stderr)
            return 75
        os.set_inheritable(lock.fileno(), True)
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve().with_name("benchmark.py")),
                *args,
            ],
        )


if __name__ == "__main__":
    raise SystemExit(main())
