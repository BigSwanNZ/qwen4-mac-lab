"""Run a bounded batch of a local, non-deploying Qwen4 experiment series."""

import argparse
import datetime
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from statistics import median
import tempfile

from benchmark import USER, model, INDEX
from compare import compare, screen
from schedule_qwen4 import POLICIES

STAGES = ("held", "quality", "complete", "context", "held")
LABELS = ("初筛", "短题核对", "完整回答", "长文检索", "复测")
ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = USER / "models" / "mlx-community" / model
DEFAULT_RUNTIME = USER / "bin" / "omlx-cluster-python"


def plan(history):
    """Start with all untested policies. Interleave confirmations after screening."""
    cycle = 1
    current = {}
    while True:
        current = {}
        for row in history:
            if row["round"] == cycle:
                current[row["policy"]] = row
        order = list(POLICIES)
        shift = (cycle - 1) % len(order)
        order = order[shift:] + order[:shift]
        for stage in range(len(STAGES)):
            for policy in order:
                last = current.get(policy)
                if (stage == 0 and last is None) or (
                    last and last["stage"] + 1 == stage and last["status"] == "advance"
                ):
                    return dict(
                        round=cycle, stage=stage, policy=policy, suite=STAGES[stage]
                    )
        cycle += 1


def decision(job, summary):
    if (
        summary["suite"] != job["suite"]
        or summary["results"]["u"]["policy"] != job["policy"]
    ):
        raise ValueError("Unexpected trial identity")
    if not summary["parity"]:
        return "diverged"
    a, b = (summary["results"][k] for k in "au")
    if job["suite"] == "context" and b["correct"] != summary["pairs"]:
        return "retrieval"
    if job["suite"] == "held" and not screen(summary):
        return "no-gain"
    if job["suite"] in ("quality", "complete", "context") and (
        b["seconds"] > a["seconds"] * 1.02 or b["p90_seconds"] > a["p90_seconds"] * 1.05
    ):
        return "latency"
    return "review" if job["stage"] == len(STAGES) - 1 else "advance"


def fingerprint(model_dir, runtime):
    """Pin local executable/configuration files. Avoid re-reading 48 GB of weights."""
    digest = hashlib.sha256()
    index = model_dir / "model.safetensors.index.json"
    if hashlib.sha256(index.read_bytes()).hexdigest() != INDEX:
        raise ValueError("Model index changed")
    for path in [runtime] + sorted(
        p
        for p in model_dir.rglob("*")
        if p.is_file()
        and ".cache" not in p.parts
        and p.suffix in {".py", ".json", ".model", ".jinja"}
    ):
        name = "launcher" if path == runtime else str(path.relative_to(model_dir))
        digest.update(
            name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
        )
    return digest.hexdigest()


def gpu_utilization():
    """Return the highest device percentage, or None if the driver omits it."""
    report = subprocess.run(
        ["/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-w", "0"],
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    return max(
        (int(x) for x in re.findall(r'"Device Utilization %"=(\d+)', report.stdout)),
        default=None,
    )


def guard(extra_workers=0):
    if shutil.disk_usage(tempfile.gettempdir()).free < 12 * 2**30:
        return "disk"
    if sys.platform == "darwin":
        vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
        page = int(re.search(r"page size of (\d+)", vm)[1])
        available = (
            sum(
                int(re.search(rf"Pages {key}:\s+(\d+)", vm)[1])
                for key in ("free", "inactive")
            )
            * page
        )
        if available < (130 + 55 * extra_workers) * 2**30:
            return "memory"
        if os.getloadavg()[0] > (os.cpu_count() or 1) * 0.85:
            return "cpu"
        loads = []
        for _ in range(3):
            time.sleep(1)
            value = gpu_utilization()
            if value is not None:
                loads.append(value)
        if loads and median(loads) >= 35:
            return "gpu"
    return ""


def trial(job, args):
    cmd = [
        sys.executable,
        "-B",
        str(ROOT / "benchmark.py"),
        "--allow-model-code",
        "--model-dir",
        str(args.model_dir),
        "--python",
        str(args.python),
        "--variants",
        "au",
        "--suite",
        job["suite"],
        "--policy",
        job["policy"],
    ]
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as p:
        try:
            data, _ = p.communicate(timeout=900)
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=50)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        if p.returncode:
            raise RuntimeError("Trial failed")
    return compare([json.loads(line) for line in data.splitlines()])


def render(data):
    nxt = plan(data["history"])

    def esc(x):
        return html.escape(str(x))

    def label(job):
        return f"第 {job['round']} 轮 · {esc(job['policy'])} · {LABELS[job['stage']]}"

    states = {
        "advance": "进入下一阶段",
        "review": "待人工复核",
        "diverged": "输出差异",
        "retrieval": "检索未通过",
        "latency": "耗时超限",
        "no-gain": "提速未达标",
    }
    rows = []
    for item in data["history"][::-1]:
        s = item["summary"]
        a, b = (s["results"][k] for k in "au")
        score = "—" if a["correct"] is None else f"{a['correct']} → {b['correct']}"
        rows.append(
            f"<tr><td>{esc(item['time'])}</td><td>{label(item)}</td>"
            f"<td>{s['median_speed_pct']:+.2f}%</td><td>{s['faster']}/{s['pairs']}</td>"
            f"<td>{a['seconds']:.2f} → {b['seconds']:.2f}</td>"
            f"<td>{s['pairs'] - len(s['mismatches'])}/{s['pairs']}</td>"
            f"<td>{score}</td><td>{states[item['status']]}</td></tr>"
        )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen4 本机验证</title>
<style>body{{background:#f4f6f6;color:#122b33;font:16px/1.7 system-ui;margin:5vw auto;width:90%;max-width:1280px}}
header{{background:#0c3340;color:white;padding:26px 32px;border-radius:16px}}strong{{color:#78e4c7}}
h1{{margin:.2em 0}}section{{overflow:auto;margin:1.5em 0}}table{{border-collapse:collapse;width:100%;background:white;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{padding:13px;text-align:left;border-bottom:1px solid #d7e0e0}}th{{color:#04655e}}a{{color:#08695e}}</style>
<header>QWEN4 MAC LAB　/　oMLX 0.8.5<h1>本机推理验证</h1>
<strong>下一项　{label(nxt)}</strong><br>最近状态　{esc(data.get("last", "尚未开始"))}</header>
<section><table><thead><tr><th>本机时间</th><th>实验</th><th>配对生成提速</th><th>胜出次数</th><th>总耗时 / 秒</th>
<th>输出一致</th><th>答对题数</th><th>判定</th></tr></thead><tbody>{"".join(rows)}</tbody></table></section>
<p>每行比较固定草稿深度 3 与一个候选策略。提速取逐对生成速率比的中位数。输出一致核对完整消息、停止原因和长度，忽略随机工具调用 ID。输出一致仍可能答错。</p>
<p>初筛和复测要求提速至少 3%，至少 10/16 次胜出，P90 耗时增加不超过 5%。中间还需核对 30 道短题、6 个完整回答和 3 次长文检索。通过后只供复核，日用服务保持原配置。</p>
<a href="https://github.com/BigSwanNZ/qwen4-mac-lab">源代码和实验路线</a></html>"""


def write(path, text):
    tmp = path.with_suffix(".new")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def step(args):
    path = args.state_dir / "history.json"
    state = json.loads(path.read_text()) if path.exists() else {"history": []}
    job = plan(state["history"])
    if args.plan:
        print(json.dumps(job))
        return 0

    def now():
        return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

    error = None
    try:
        reason = guard()
        if reason:
            state["last"] = now() + " skipped " + reason
        else:
            identity = fingerprint(args.model_dir, args.python)
            if state.setdefault("identity", identity) != identity:
                raise ValueError("Runtime launcher or model metadata changed")
            summary = trial(job, args)
            verdict = decision(job, summary)
            state["history"].append(
                dict(**job, time=now(), status=verdict, summary=summary)
            )
            state["last"] = now() + " " + verdict
    except Exception as exc:
        state["last"] = now() + " retry " + type(exc).__name__
        error = exc
    write(path, json.dumps(state, ensure_ascii=False, indent=2))
    write(args.state_dir / "index.html", render(state))
    print(state["last"])
    if error:
        raise error
    return bool(reason)


def run_batch(args):
    start = time.monotonic()
    for i in range(args.steps):
        if i:
            if time.monotonic() - start > 1800:
                break
            if args.night_batch and not 2 <= datetime.datetime.now().hour < 5:
                break
            time.sleep(3)
        if step(args):
            break
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state-dir", required=True, type=Path)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--python", type=Path, default=DEFAULT_RUNTIME)
    p.add_argument(
        "--plan", action="store_true", help="Print next job without inference"
    )
    p.add_argument("--allow-model-code", action="store_true")
    p.add_argument(
        "--steps",
        type=int,
        choices=range(1, 9),
        default=1,
        help="Maximum sequential trials (default 1)",
    )
    p.add_argument(
        "--night-batch",
        action="store_true",
        help="Allow additional trials only between 02:00 and 05:00 local time",
    )

    args = p.parse_args()
    if args.plan:
        return step(args)
    if not args.allow_model_code:
        p.error("Review the model code before enabling experiments")
    os.umask(0o077)
    args.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    with (args.state_dir / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
