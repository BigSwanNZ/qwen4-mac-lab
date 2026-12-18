"""Isolated Qwen4 inference trials. See README.md for prerequisites."""

import argparse
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
import urllib.request
import urllib.error
import zipfile
import signal
import tempfile
import contextlib
import re
from schedule_qwen4 import POLICIES
from cases import (
    coding_series,
    mixed_jobs,
    pair_jobs,
    reuse_jobs,
    sparse_jobs,
    score_mixed,
    cold_document,
    code_contract,
    followup,
    series,
    COMPLETE,
    OPEN,
    quality_cases,
    verify,
    longjob,
    document,
)

HEADS = {
    "h": "compact",
    "j": "wide",
    "k": "full",
    "v": "compact",
    "w": "wide",
    "z": "full",
}

RC_VARIANTS = frozenset("efivwzyn")
DIAGNOSTICS = {
    "gdn": "D",
    "latency": "L",
    "ceiling": "U",
    "sparse": "S",
    "sparseedge": "S",
    "moebudget": "B",
    "joint": "J",
    "hcrows": "H",
    "coldmap": "Y",
    "bulk": "K",
    "streamcost": "7",
    "gatecost": "8",
    "gatepair": "9",
    "dispatch": "A",
    "downrows": "C",
    "mixer": "I",
    "launch": "N",
    "bands": "Q",
    "bucketproof": "G",
    "combinedtrace": "M",
    "readcost": "0",
    "overlap": "1",
    "widthcost": "5",
    "widthflip": "6",
    "depthcost": "E",
    "depthflip": "F",
    "ranktrace": "T",
    "rank": "R",
}
VARIANTS = frozenset("abcdefgiumxhjkvwzrynsltpoqPVWZXO234") | frozenset(
    DIAGNOSTICS.values()
)
BASE = pathlib.Path(__file__).resolve().parent
P = pathlib.Path
ROOT = P.cwd()
USER = P.home() / ".omlx"
MODEL_DIR = None
RUNTIME = None
POLICY = "balanced"
WHEEL = "https://github.com/jundot/omlx/releases/download/v0.8.6rc2/omlx-0.8.6rc2-cp311-cp311-macosx_15_0_universal2.whl"
SHA = "0bea4d8917951a93eee5147b1b8175bfa2dcd62f4e61bab54ae9c6ef294534be"
INDEX = "a4e5e4ea2be48c9bfa66d300d2a0128f8f5ca407557c06c17fabec6f15167e50"
model = "Qwen4-35B-A3B-oQ6e-mtp"
net = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ask(k, text, limit=256, think=True, greedy=True, extra=None):
    port = pathlib.Path(k, "port").read_text().strip()
    data = dict(
        model=model,
        messages=[dict(role="user", content=text)],
        max_tokens=limit,
        stream=False,
        chat_template_kwargs={"enable_thinking": think},
        enable_thinking=think,
    )
    if greedy:
        data.update(temperature=0, top_p=1, top_k=0)
    else:
        data.update(temperature=1.0, top_p=0.95, top_k=20)
    if extra:
        data.update(extra)
    req = urllib.request.Request(
        "http://127.0.0.1:" + port + "/v1/chat/completions",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        with net.open(req, timeout=260) as f:
            reply = json.load(f)
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"Inference failed with HTTP {err.code}") from err
    return dict(
        wall=time.perf_counter() - start, usage=reply["usage"], **reply["choices"][0]
    )


jobs = [
    (
        "zh",
        "给工程师写一份技术说明，解释如何为离线巡检应用设计可验证的数据同步，至少1000字。包括冲突、去重、权限和恢复，用自然的中文展开，少用套话。",
        False,
    ),
    (
        "py",
        "Write a complete Python 3 implementation of a sorted interval index with insert, range query, merge, deletion, and at least 10 unittest cases. Return only code.",
        False,
    ),
    (
        "plan",
        "一个装配厂有两条生产线，切换产品需4小时，订单交付日期不一，物料可能延迟。设计一个不依赖大规模求解器的排程方案，逐步讲解具体算法、异常处理和测试。请至少写1200字。",
        True,
    ),
    (
        "reason",
        "一个仓库按批次购入钢件，5次到货的数量依次是125、86、109、75、210，单价分别是31.2、30.8、33、28.7和35。每次到货后依次领用55、93、80、60、133件。分别按先进先出和移动加权平均计算期末库存成本，给出差额和逐步核算过程，中间不舍入。",
        True,
    ),
]


def one(k, task, n, rep, greedy=True):
    name, prompt, think = task[:3]
    log = pathlib.Path(k, "run.log")
    offset = log.stat().st_size
    r = ask(k, prompt, n, think, greedy, task[3] if len(task) > 3 else None)
    with log.open("rb") as f:
        f.seek(offset)
        s = f.read().decode(errors="replace")
    mtp = next(
        (
            line.split(" - INFO - ")[-1]
            for line in s.splitlines()
            if "tok/cycle=" in line
        ),
        "",
    )
    if k in "ui" and "Q4_LAB_SCHEDULER_ACTIVE=" + POLICY not in s:
        raise RuntimeError("Scheduler did not run on this request")
    u = r["usage"]
    msg = r["message"]
    y = dict(
        k=k,
        name=name,
        n=n,
        rep=rep,
        greedy=greedy,
        think=think,
        t=u["generation_tokens_per_second"],
        p=u["prompt_tokens"],
        g=u["completion_tokens"],
        rea=u.get("completion_tokens_details", {}).get("reasoning_tokens", 0),
        ttft=u["time_to_first_token"],
        wall=r["wall"],
        finish=r["finish_reason"],
        cycles=int(m.group(1)) if (m := re.search(r"cycles=(\d+)", mtp)) else None,
        policy=POLICY if k in "ui" else None,
        case_sha256=hashlib.sha256(
            json.dumps(task, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        checkpoint_index=INDEX,
        cached=u.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        msg=msg,
    )
    traces = re.findall(r"^LAB_WINDOWS=(.*)$", s, flags=re.MULTILINE)
    if traces:
        if len(traces) != 1:
            raise RuntimeError("Multiple traces for a single response")
        y["trace"] = json.loads(traces[0])
    if k in "ryns":
        y["reference_ready"] = ("LAB_REFERENCE_READY=" + name.split("-")[0]) in s
        y["reference_proposed"] = sum(
            map(int, re.findall(r"LAB_REFERENCE_LENGTH=(\d+)", s))
        )
        y["ref_windows"] = s.count("LAB_REFERENCE_LENGTH=")
        y["reference_used"] = "LAB_REFERENCE_USED" in s
    if k == "s":
        y["gate"] = next(iter(re.findall(r"LAB_GATE_READY=(\S+)", s)), None)
        y["cutoffs"] = s.count("LAB_REF_PAUSE")
        if not greedy:
            y["reference_ready"] = "LAB_REFERENCE_READY=" in s
            y["sample_bypass"] = s.count("LAB_SAMPLE_BYPASS") == 1
    if k == "n":
        y["edit_mode"] = next(iter(re.findall(r"LAB_EDIT=(active|skip)", s)), "off")
    if k in HEADS:
        y["draft_head"] = HEADS[k]
        y["draft_active"] = ("LAB_DRAFT_HEAD=" + HEADS[k]) in s
    if k in "aqS" and "LAB_PREFILL_SIZE=" in s:
        y["steps"] = list(map(int, re.findall(r"LAB_PREFILL_SIZE=(\d+)", s)))
    if k == "V":
        markers = re.findall(r"^LAB_QSA_GROUP=(.*)$", s, flags=re.MULTILINE)
        if len(markers) > 1:
            raise ValueError("Repeated sparse marker")
        y["grouped"] = json.loads(markers[0]) if markers else None
    if k == "P":
        y["expert_kernel"] = next(iter(re.findall(r"LAB_EXPERT_KERNEL=(\S+)", s)), None)
    if k == "g":
        y["graph_active"] = "LAB_MOE_COMPILED" in s
    if k == "m":
        y["tile_active"] = "Q4_LAB_TILE_ACTIVE=metal" in s
    return y


def record(suite, row):
    msg = row.pop("msg", {})
    for tool in msg.get("tool_calls") or []:
        tool.pop("id", None)
    row["comparable_sha256"] = hashlib.sha256(
        json.dumps(msg, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    print(
        json.dumps(dict(suite=suite, **row), ensure_ascii=False, allow_nan=False),
        flush=True,
    )


def worker(k):
    if k in RC_VARIANTS:
        sys.path.insert(0, str(P.cwd().parent / "rc"))
    import omlx
    from omlx.cli import main

    if omlx.__version__ != ("0.8.6rc2" if k in RC_VARIANTS else "0.8.5"):
        raise ValueError("Unexpected oMLX version")
    if k in "iu":
        import schedule_qwen4

        schedule_qwen4.install(os.environ["Q4_POLICY"])
    if k in "ryns":
        import reference_draft

        reference_draft.install(adapt=k == "n", gate=k == "s")
    if k in HEADS:
        import draft_head

        draft_head.install(HEADS[k])
    if k == "m":
        import qsa_tile

        qsa_tile.install(proof=os.environ.get("Q4_TILE_PROOF") == "1")
    if k == "g":
        import moe_graph

        moe_graph.install(proof=os.environ.get("Q4_TILE_PROOF") == "1")
    if k == "9":
        import gate_path

        gate_path.install()
    if k in ("K", "7", "8"):
        import bulk_probe

        bulk_probe.install(stream={"K": None, "7": "all", "8": "gates"}[k])
    if k == "Y":
        import cold_map

        cold_map.install()
    if k in ("W", "Z", "O", "2", "4"):
        import hc_path

        hc_path.install(mixer=k in ("Z", "O", "2", "4"))
    if k in ("3", "4"):
        import overlap_path

        overlap_path.install()
    if k in ("X", "O", "2", "4"):
        import bucket_head

        bucket_head.install()
    if k == "V":
        import sparse_path

        sparse_path.install()
    if k in ("T", "R", "B", "J", "H", "E", "F", "A", "C", "I", "N", "Q"):
        import branch_probe

        branch_probe.install(
            k == "R",
            deep=k if k in ("E", "F") else None,
            dispatch=k == "A",
            bands=k == "Q",
            budget=k == "B",
            joint=k if k in ("H", "J", "C", "I", "N") else None,
        )
    if k in ("M", "0", "1", "5", "6"):
        import branch_probe
        import bucket_head
        import hc_path

        mixer_scope = hc_path.install(mixer=True)
        draft_scope = bucket_head.install()
        branch_probe.install(
            False,
            joint=k if k == "1" else None,
            expert=(mixer_scope, draft_scope) if k in ("0", "1") else None,
            width=(mixer_scope, draft_scope, k == "6") if k in ("5", "6") else None,
        )
    if k == "G":
        import branch_probe
        import bucket_head

        branch_probe.install(False)
        bucket_head.install(proof=True)
    if k == "S":
        import sparse_probe

        sparse_probe.install()
    if os.environ.get("Q4_COLD") in ("cold", "coldproof", "boundary"):
        import prefill_schedule

        prefill_schedule.install(
            k == "q",
            os.environ["Q4_COLD"] != "cold",
            os.environ["Q4_COLD"] == "boundary",
        )
    if os.environ.get("Q4_CYCLES") in ("1", "routes"):
        import cycle_trace

        cycle_trace.install(routes=os.environ["Q4_CYCLES"] == "routes")
    if k == "o":
        import prefill_probe

        prefill_probe.install()
    if k == "P":
        import expert_path

        expert_path.install(proof=os.environ.get("Q4_TILE_PROOF") == "1")
    if k == "U":
        import head_cost

        head_cost.install()
    if k == "L":
        import latency_probe

        latency_probe.install()
    if k == "D":
        import gdn_probe

        gdn_probe.install()
    if k == "p":
        import moe_probe

        moe_probe.install()
    if k == "x":
        import timing

        assert timing.bg._run_verify_cycle_chain is timing.observe
    main()


def launch(
    k, children, proof=False, cold="", cycles="0", sample_probe=False, route=None
):
    root = ROOT / k
    root.mkdir()
    (root / "models").mkdir()
    (root / "models" / model).symlink_to(MODEL_DIR, target_is_directory=True)
    dep = {
        "a": 3,
        "b": 2,
        "c": 1,
        "d": None,
        "e": 3,
        "f": 2,
        "u": 3,
        "i": 3,
        "m": 3,
        "x": 3,
        "p": 3,
        "P": 3,
        "V": 3,
        "W": 3,
        "Z": 3,
        "O": 3,
        "X": 3,
        **dict.fromkeys("234", 3),
        **dict.fromkeys(DIAGNOSTICS.values(), 3),
        "o": 3,
        "q": 3,
        "g": 3,
        **dict.fromkeys(HEADS, 3),
        "r": 3,
        "s": 3,
        "y": 3,
        "n": 3,
        "l": 3,
        "t": 3,
    }[k]
    cfg = dict(
        max_context_window=131072,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        enable_thinking=True,
        preserve_thinking=True,
        mtp_enabled=True,
        trust_remote_code=True,
        repetition_penalty=1.0,
    )
    if dep:
        cfg["mtp_fixed_depth"] = dep
    else:
        cfg["mtp_adaptive_max_depth"] = 3
    (root / "model_settings.json").write_text(
        json.dumps({"version": 3, "models": {model: cfg}})
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    (root / "port").write_text(port)
    env = {
        **{
            k: os.environ[k]
            for k in (
                "PATH",
                "LANG",
                "LC_ALL",
                "USER",
                "LOGNAME",
                "__CF_USER_TEXT_ENCODING",
            )
            if k in os.environ
        },
        "Q4_POLICY": POLICY,
        "Q4_COLD": cold,
        "Q4_CYCLES": cycles,
        "Q4_TILE_PROOF": "1" if proof else "0",
        "HOME": str(root),
        "TMPDIR": str(root),
        "TMP": str(root),
        "TEMP": str(root),
        "XDG_CACHE_HOME": str(root / "cache"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "Q4_TEMP_WORKER": k,
        "HF_HOME": str(root / "hf"),
    }
    args = [
        RUNTIME,
        BASE / "benchmark.py",
        "serve",
        "--base-path",
        root,
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "--model-dir",
        root / "models",
        *(
            [
                "--paged-ssd-cache-dir",
                str(root / "blocks"),
                "--paged-ssd-cache-max-size",
                "12GB",
                "--hot-cache-max-size",
                "8GB" if k == "t" else "0",
            ]
            if k in "lt"
            else ["--no-cache"]
        ),
        "--headless",
    ]
    with (root / "run.log").open("wb") as log:
        proc = subprocess.Popen(
            args, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    children.append(proc)
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError((root / "run.log").read_text()[-900:])
        try:
            with net.open("http://127.0.0.1:" + port + "/health", timeout=0.5) as resp:
                if json.load(resp).get("pid") == proc.pid:
                    break
        except (OSError, ValueError):
            pass
        time.sleep(0.2)
    else:
        raise RuntimeError("No local worker health signal")
    for g in (False, True):
        if route and g:
            import overlap_cases

            record(
                route,
                overlap_cases.checked(one, k, overlap_cases.WARM, 90, 0, greedy=True),
            )
            continue
        if sample_probe and g:
            (root / "reference-mode").write_text("seed-sample")
        ask(k, "写一篇关于高层建筑材料追踪的文章，要求不少于1200字。", 90, True, g)
    if sample_probe:
        (root / "reference-mode").write_text("read-sample")


def score_probe(row, answer):
    if answer:
        content = row["msg"].get("content") or ""
        row["ok"] = (
            content.strip().splitlines() == answer
            if row["name"] == "racks"
            else all(line in content for line in answer)
        )


def run(suite, ks, reuse_round=0):
    if suite in ("routepair", "routecheck", "routecold"):
        import overlap_cases

        if suite != "routepair":
            overlap_cases.controls(one, record, suite)
        else:
            overlap_cases.run(one, record)
        return
    if suite in ("bucketlive", "bucketcheck"):
        import bucket_cases

        bucket_cases.run(one, record, control=suite == "bucketcheck")
        return
    if suite == "gatepair":
        import gate_path

        gate_path.run(ks, one, record)
        return
    if suite in ("bulk", "streamcost", "gatecost"):
        import bulk_probe

        bulk_probe.run(ks, one, record)
        return
    if suite == "coldmap":
        import cold_map

        marker = P(ks, "map-mode")
        path = P(ks, "map-results")
        try:
            for task, expected, rep, mode in cold_map.plan():
                path.write_text("")
                marker.write_text(mode)
                row = one(ks, task, 256, rep)
                text = row["msg"].get("content") or ""
                row["ok"] = text.strip().splitlines() == expected
                row["chunks"] = [json.loads(s) for s in path.read_text().splitlines()]
                record(suite, row)
        finally:
            marker.unlink(missing_ok=True)
        return
    if suite in ("hcpair", "mixpair", "mixseeds"):
        if suite != "hcpair":
            import mixer_cases as cases
        else:
            import hc_cases as cases

        path = P(ks[1], "hc-results")
        marker = P(ks[1], "hc-on")
        marker.touch()
        try:
            plan = cases.seeded_plan if suite == "mixseeds" else cases.plan
            for task, limit, expected, rep, greedy, k in plan():
                path.unlink(missing_ok=True)
                row = one(k, task, limit, rep, greedy=greedy)
                row["ok"] = cases.score(
                    task[0], row["msg"].get("content") or "", expected
                )
                if k == ks[1]:
                    row["hc"] = json.loads(path.read_text())
                record(suite, row)
        finally:
            marker.unlink(missing_ok=True)
        return
    if suite in (
        "rankbase",
        "ranktrace",
        "rank",
        "moebudget",
        "joint",
        "hcrows",
        "depthcost",
        "depthflip",
        "dispatch",
        "downrows",
        "mixer",
        "launch",
        "bands",
        "bucketproof",
        "combinedtrace",
        "readcost",
        "overlap",
        "widthcost",
        "widthflip",
    ):
        from branch_cases import jobs as rank_jobs, score, secondary_check

        controls = ("bucket", "hc") if ks in ("M", "0", "1", "5", "6") else ()
        marker = P(ks, "rank-on")
        path = P(ks, "rank-results")
        try:
            for task, limit, expected in rank_jobs():
                if ks != "a":
                    path.unlink(missing_ok=True)
                    if ks == "G":
                        P(ks, "bucket-results").unlink(missing_ok=True)
                    for tag in controls:
                        P(ks, tag + "-results").unlink(missing_ok=True)
                        P(ks, tag + "-on").touch()
                    marker.touch()
                row = one(ks, task, limit, 0)
                row["ok"] = score(task[0], row["msg"].get("content") or "", expected)
                if ks != "a":
                    row["branch"] = json.loads(path.read_text())
                    for tag in controls:
                        row[tag] = json.loads(P(ks, tag + "-results").read_text())
                    if ks == "G":
                        row["branch"]["bucket"] = json.loads(
                            P(ks, "bucket-results").read_text()
                        )
                    if ks == "R":
                        row["branch"]["secondary"] = secondary_check(
                            task[0], row["msg"].get("content") or "", expected
                        )
                record(suite, row)
        finally:
            marker.unlink(missing_ok=True)
            for tag in controls:
                P(ks, tag + "-on").unlink(missing_ok=True)
        return
    if suite == "sparsepair":
        for rep in range(2):
            for j, (task, limit, expected) in enumerate(sparse_jobs()):
                for k in ks if (rep + j) % 2 == 0 else ks[::-1]:
                    row = one(k, task, limit, rep)
                    text = row["msg"].get("content") or ""
                    row["ok"] = (
                        all(line in text for line in expected)
                        if task[0] == "context390"
                        else text.strip().splitlines() == expected
                    )
                    record(suite, row)
        return
    if suite in ("sparsebase", "sparse", "sparseedge"):
        from sparse_probe import LENGTHS

        marker = P(ks, "sparse-on")
        path = P(ks, "sparse-log")
        try:
            for n in (390,) if suite == "sparseedge" else LENGTHS:
                if suite == "sparseedge":
                    task = longjob(n)
                    data = document(n)
                    expected = [data[i - 1] for i in (17, 195, 381)]
                else:
                    task, expected = cold_document(n)
                if ks == "S":
                    marker.write_text(suite)
                    path.write_text("")
                row = one(ks, task, 192, 0)
                text = row["msg"].get("content") or ""
                row["ok"] = (
                    all(line in text for line in expected)
                    if suite == "sparseedge"
                    else text.strip().splitlines() == expected
                )
                if ks == "S":
                    row["trace"] = [
                        json.loads(line) for line in path.read_text().splitlines()
                    ]
                record(suite, row)
        finally:
            marker.unlink(missing_ok=True)
        return
    if suite in ("prefill", "cold", "coldproof"):
        observe = suite != "cold"
        lengths = (1200,) if suite == "coldproof" else (390, 1200, 2400)
        for j, n in enumerate(lengths):
            task, expected = cold_document(n)
            for rep in range(1 if observe else 2):
                for k in ks if (rep + j) % 2 == 0 else ks[::-1]:
                    if observe:
                        P(k, "prefill-log").write_text("")
                        P(k, "prefill-on").touch()
                    row = one(k, task, 192, rep)
                    row["ok"] = (
                        row["msg"].get("content") or ""
                    ).strip().splitlines() == expected
                    if observe:
                        P(k, "prefill-on").unlink()
                        row["chunks"] = [
                            json.loads(line)
                            for line in P(k, "prefill-log").read_text().splitlines()
                        ]
                        boundary_path = P(k, "boundary-log")
                        if boundary_path.exists():
                            row["boundary"] = [
                                json.loads(line)
                                for line in boundary_path.read_text().splitlines()
                            ]
                        if not row["chunks"]:
                            raise RuntimeError("No prefill recorded")
                    record(suite, row)
        return
    if suite in ("latency", "ceiling"):
        from latency_probe import order
        from head_cost import plan

        marker = P(ks, "probe-" + suite)
        path = P(ks, suite + "-results")
        tasks = list(reuse_jobs(jobs))
        if suite == "latency":
            attempts = (
                (job, mode, rep)
                for rep in range(2)
                for j, job in enumerate(tasks)
                for mode in order(j, rep)
            )
        else:
            attempts = ((job, mode, rep) for job in tasks for mode, rep in plan())
        try:
            for (task, limit, answer), mode, rep in attempts:
                marker.write_text(mode)
                path.unlink(missing_ok=True)
                row = one(ks, task, limit, rep)
                trace = json.loads(path.read_text())
                if trace["mode"] != mode:
                    raise RuntimeError("Diagnostic mode mismatch")
                row.update(trace)
                score_probe(row, answer)
                record(suite, row)
        finally:
            marker.unlink(missing_ok=True)
        return
    if suite in ("reuse", "gdn"):
        tag = "moe" if suite == "reuse" else "gdn"
        marker = P(ks, "probe-" + tag)
        path = P(ks, tag + "-results")
        marker.write_text(f"reuse-{reuse_round}" if suite == "reuse" else "gdn")
        try:
            for task, limit, answer in reuse_jobs(jobs):
                path.write_text("")
                row = one(ks, task, limit, reuse_round)
                row["records"] = [
                    json.loads(line) for line in path.read_text().splitlines()
                ]
                score_probe(row, answer)
                record(suite, row)
        finally:
            marker.unlink(missing_ok=True)
        return
    if suite == "moe":
        marker = P("p/probe-moe")
        marker.touch()
        try:
            for task in jobs[:2]:
                path = P("p/moe-results")
                path.write_text("")
                one("p", task, 192, 0)
                records = [json.loads(line) for line in path.read_text().splitlines()]
                if len(records) < 2:
                    raise ValueError("Insufficient four-row MoE captures")
                print(
                    json.dumps(dict(suite=suite, case=task[0], records=records)),
                    flush=True,
                )
        finally:
            marker.unlink(missing_ok=True)
        return
    if suite == "proof":
        from tile_proof import check_records

        from moe_graph import check_graph

        path = P(ks, "proof.jsonl")
        for task in (jobs[0], longjob(71), longjob(390)):
            path.write_text("")
            row = one(ks, task, 160, 0)
            probes = [json.loads(line) for line in path.read_text().splitlines()]
            if ks == "P":
                import expert_path

                expert_path.check(probes)
            elif ks == "g":
                check_graph(probes)
            else:
                check_records(task[0], probes)
            print(
                json.dumps(
                    dict(
                        suite=suite, k=ks, name=task[0], prompt=row["p"], probes=probes
                    )
                ),
                flush=True,
            )
        return
    if suite == "profile":
        flag = P("x/measure")
        traces = P("x/measured.jsonl")
        trials = []
        try:
            for index, q in enumerate([jobs[0], jobs[1], jobs[2], longjob(390)]):
                flag.write_text("ablate" if index in (0, 3) else "phase")
                record(suite, one("x", q, 160 if index == 3 else 256, 0, index != 2))
                if not flag.is_file():
                    raise RuntimeError("Profile capture failed")
                rows = traces.read_text().splitlines()[len(trials) :]
                if not rows:
                    raise RuntimeError("Missing profile records")
                trials.extend(dict(case=q[0], **json.loads(line)) for line in rows)
            replays = [v for trial in trials for v in trial.get("replay", [])]
            if not replays or not all(item[2] for item in replays):
                raise ValueError("Empty replay or changed verifier output")
            for trial in trials:
                print(json.dumps({"suite": "trace", **trial}))
        finally:
            flag.unlink(missing_ok=True)
        return
    orders = ["aeiu", "eiau", "iuae", "ieua", "euai", "auie"]

    def order(base):
        if set(ks).intersection(HEADS) or "g" in ks or ks in ("as", "aP", "aV"):
            mapping = dict(zip("aeiu", ks))
            fixed = "".join(mapping[c] for c in base if c in mapping)
            return fixed + "".join(c for c in ks if c not in fixed)
        if "m" in ks and "u" not in ks:
            base = base.replace("u", "m")
        return "".join(k for k in base if k in ks) + "".join(
            k for k in ks if k not in base
        )

    if suite in ["quality", "daily"]:
        for j, (q, answer) in enumerate(quality_cases()):
            daily = suite == "daily"
            if daily and j % 6 >= 3:
                continue
            if daily:
                q = (*q[:2], True, *q[3:])
            for k in order(orders[((j // 6 * 3 + j % 6) if daily else j) % 6]):
                y = one(k, q, 1024 if daily else 128, 0, not daily)
                y["ok"] = verify(y["msg"], y["name"], answer) and y["finish"] in [
                    "stop",
                    "tool_calls",
                ]
                record(suite, y)
    elif suite == "complete":
        for j, q in enumerate(COMPLETE):
            for k in order(orders[j]):
                record(suite, one(k, q, 2048, 0))
    elif suite == "recheck":
        for rep, seq in enumerate(orders):
            for k in order(seq):
                record(suite, one(k, OPEN[6], 256, rep))
    elif suite == "followup":
        for n in (390, 1200):
            for index in range(4):
                task, answers = followup(n, index)
                order_offset = (index + (n == 1200)) % len(ks)
                for k in ks[order_offset:] + ks[:order_offset]:
                    row = one(k, task, 192, 0)
                    row["ok"] = (
                        row["msg"].get("content") or ""
                    ).strip().splitlines() == answers
                    record(suite, row)
    elif suite == "paircheck":
        for rep in range(2):
            for j, (task, expected) in enumerate(pair_jobs()):
                for k in ks if (rep + j) % 2 == 0 else ks[::-1]:
                    row = one(k, task, 1792, rep)
                    row["ok"] = score_mixed(row["msg"].get("content") or "", expected)
                    record(suite, row)
    elif suite in ("mixed", "mixedtrace"):
        for rep in range(2 if suite == "mixed" else 1):
            for j, (task, expected) in enumerate(mixed_jobs()):
                group, idx = task[0].split("-")
                pos = j % len(ks)
                order = ks[pos:] + ks[:pos]
                for k in order if rep == 0 else order[::-1]:
                    if k in "rs":
                        P(k, "reference-mode").write_text(
                            ("seed-" if idx == "0" else "read-") + group
                        )
                    row = one(k, task, 1792, rep)
                    row["ok"] = score_mixed(row["msg"].get("content") or "", expected)
                    record(suite, row)
    elif suite == "refcheck":
        for j, (task, expected) in enumerate(coding_series()):
            group, idx = task[0].split("-")
            seq = ks[j % len(ks) :] + ks[: j % len(ks)]
            for k in seq:
                if k in "ryn":
                    P(k, "reference-mode").write_text(
                        ("seed-" if idx == "0" else "read-") + group
                    )
                row = one(k, task, 1792, 0)
                source = row["msg"].get("content") or ""
                row["changed_input_present"] = expected[0] in source
                row["ok"] = code_contract(source, expected)
                record(suite, row)
    elif suite == "series":
        for j, task in enumerate(series()):
            key, idx = task[0].split("-")
            for k in ks if j % 2 == 0 else ks[::-1]:
                if k in "ryn":
                    P(k, "reference-mode").write_text(
                        ("seed-" if idx == "0" else "read-") + key
                    )
                row = one(k, task, 1280, 0)
                row["changed_input_present"] = ("cedar", "birch", "maple", "olive")[
                    int(idx)
                ] in (row["msg"].get("content") or "").lower()
                record(suite, row)
    elif suite == "longdecode":
        for n, layout in [(1200, ks), (2400, ks[::-1])]:
            for rep, seq in enumerate((layout, layout[::-1])):
                for k in seq:
                    y = one(k, longjob(n), 768, rep)
                    doc = document(n)
                    y["ok"] = all(
                        doc[i - 1] in y["msg"]["content"] for i in (17, n // 2, n - 9)
                    )
                    record(suite, y)
    elif suite == "context":
        for rep, seq in enumerate(["aeiu", "iuea", "euai"]):
            for k in order(seq):
                y = one(k, longjob(390), 256, rep)
                y["ok"] = all(
                    document(390)[i - 1] in y["msg"]["content"] for i in (17, 195, 381)
                )
                record(suite, y)
    elif suite == "screen":
        for greedy, indices in [(True, range(4)), (False, [2, 3])]:
            for i in indices:
                seq = order(["abdc", "bdca", "dcab", "cabd"][i])
                for rep, seq2 in enumerate([seq, seq[::-1]]):
                    for k in seq2:
                        record(suite, one(k, jobs[i], 256, rep, greedy))
    elif suite == "smoke":
        for k in ks:
            record(suite, one(k, jobs[0], 96, 0))
    else:
        for j, q in enumerate(OPEN):
            if suite == "sample":
                for k in order(orders[j % 6]):
                    record(suite, one(k, (*q[:2], True), 384, 0, False))
            else:
                seq = order(["aeiu", "euai", "iuae", "uiae"][j % 4])
                for rep, seq2 in enumerate([seq, seq[::-1]]):
                    for k in seq2:
                        record(suite, one(k, q, 256, rep))


def read_prompts(lines):
    prompts = []
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        if (
            not isinstance(row, dict)
            or set(row) != {"prompt", "thinking", "max_tokens"}
            or not isinstance(row["prompt"], str)
            or not row["prompt"].strip()
            or type(row["thinking"]) is not bool
            or type(row["max_tokens"]) is not int
            or not 1 <= row["max_tokens"] <= 16384
        ):
            raise ValueError(
                "Expected prompt, explicit boolean thinking, and max_tokens from 1 to 16384"
            )
        prompts.append(row)
    if not 2 <= len(prompts) <= 64:
        raise ValueError("Use one related batch of 2 to 64 prompts")
    return prompts


def local_batch(k, prompts):
    """Local, single-owner, explicit greedy jobs. Output includes model text."""
    for i, item in enumerate(prompts):
        if k in "ryn":
            P(k, "reference-mode").write_text("read-local" if i else "seed-local")
        y = one(
            k, (f"local-{i}", item["prompt"], item["thinking"]), item["max_tokens"], 0
        )
        print(
            json.dumps(
                dict(
                    index=i,
                    message=y["msg"],
                    finish=y["finish"],
                    tokens=y["g"],
                    seconds=y["wall"],
                    decode_tps=y["t"],
                    reference_windows=y.get("ref_windows", 0),
                ),
                ensure_ascii=False,
                allow_nan=False,
            ),
            flush=True,
        )


def benchmark():
    global ROOT, MODEL_DIR, RUNTIME, POLICY
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--suite",
        choices=[
            "complete",
            "audit",
            "proof",
            "moe",
            "reuse",
            *DIAGNOSTICS,
            "hcpair",
            "mixpair",
            "mixseeds",
            "bucketlive",
            "bucketcheck",
            "routepair",
            "routecheck",
            "routecold",
            "rankbase",
            "sparsebase",
            "sparsepair",
            "prefill",
            "cold",
            "coldproof",
            "recheck",
            "smoke",
            "held",
            "quality",
            "daily",
            "sample",
            "context",
            "longdecode",
            "series",
            "refcheck",
            "mixed",
            "mixedtrace",
            "paircheck",
            "local",
            "followup",
            "profile",
            "screen",
        ],
        default="smoke",
    )
    parser.add_argument(
        "--variants",
        help="a: installed, u: installed + scheduler, e: RC2, i: RC2 + scheduler, b/c: depth 2/1, d: native adaptive, f: RC2 depth 2, m: installed + dense-prefix Metal tile, h/j/k: compact/wide/full draft on installed, v/w/z: same on RC2, r/y: reference series on installed/RC2, n: edit-aware RC2 reference, s: installed with gated references, l/t: disk/hot cache, g: compiled MoE, p: replay MoE, P: paired Q6 Metal gate, D: recurrent rollback replay, L: cycle timing, U: draft cost diagnostic, S: sparse verifier diagnostic, V: grouped masked attention, T: trajectory hash, R: branch diagnostic, B: expert cost, J: joint verifier and draft costs, H: multi-row hyper-connections, W: paired HC up projection, Y: stock prefill attribution, K: isolated prefill layer replay, 7: streamed prefill layers, 8: full-length recurrent controls, 9: proved GDN tiles and retrieval pairs, E: conditional depth replay, F: reversed depth replay, A: graph submission and loaded projection bytes, C: shared Q6 down weights, I: cooperative Q8 mixer, X: dynamic draft vocabulary, O: dynamic drafts plus mixer, G: Q8 draft score proof, Q: proposal coverage by prior scores, N: device launch controls, M: combined reference trajectory, 0: routed Q6 read controls, 1: shared expert overlap, 2/3/4: dynamic mixer control, shared top-k, both with active warmup, 5/6: combined width pricing in paired orders, Z: paired down and up in live greedy verification, o: prefill trace, q: wide prefill",
    )
    parser.add_argument(
        "--wheel", type=P, help="Use a local verified RC2 wheel instead of fetching it."
    )
    parser.add_argument(
        "--model-dir", type=P, default=USER / "models" / "mlx-community" / model
    )
    parser.add_argument(
        "--python",
        type=P,
        default=USER / "bin" / "omlx-cluster-python",
        help="Python executable with MLX and oMLX",
    )
    parser.add_argument(
        "--allow-model-code",
        action="store_true",
        help="Allow the trusted model's local Python tokenizer and chat renderer",
    )
    parser.add_argument(
        "--download-rc",
        action="store_true",
        help="Fetch the digest-pinned RC2 wheel for RC variants",
    )
    parser.add_argument("--policy", choices=tuple(POLICIES), default="balanced")
    parser.add_argument(
        "--boundary",
        action="store_true",
        help="On coldproof, also hash GDN, MoE and QSA sublayers around the first step boundary",
    )
    parser.add_argument(
        "--cycle-trace",
        action="store_true",
        help="Record per-cycle singleton dispatch metrics for synthetic series",
    )
    parser.add_argument(
        "--route-trace",
        action="store_true",
        help="Count routed expert reuse in a separate reference diagnostic",
    )
    parser.add_argument(
        "--reuse-round",
        type=int,
        choices=(0, 1, 2, 3),
        default=0,
        help="Expert replay order 0/1, stage attribution 2 or binding attribution 3",
    )
    args = parser.parse_args()
    if args.reuse_round and args.suite != "reuse":
        parser.error("Use --reuse-round only with --suite reuse")
    if args.route_trace and not (
        args.cycle_trace and args.suite == "series" and args.variants == "r"
    ):
        parser.error("Use --route-trace with --suite series --variants r --cycle-trace")
    if args.suite == "mixedtrace" and not args.cycle_trace:
        parser.error("Use --cycle-trace for mixedtrace")
    if args.cycle_trace and args.suite not in ("series", "refcheck", "mixedtrace"):
        parser.error("Cycle tracing is restricted to synthetic series")
    if args.boundary and args.suite != "coldproof":
        parser.error("Use --boundary only with --suite coldproof")
    if not args.allow_model_code:
        parser.error(
            "Review the checkpoint, then pass --allow-model-code to use its tokenizer"
        )
    RUNTIME = args.python.expanduser().absolute()
    MODEL_DIR = args.model_dir.expanduser().resolve()
    POLICY = args.policy
    if not RUNTIME.is_file() or not os.access(RUNTIME, os.X_OK):
        parser.error("Set --python to an executable oMLX runtime")
    if args.wheel:
        args.wheel = args.wheel.expanduser().resolve()
    ks = args.variants or {
        "profile": "x",
        "moe": "p",
        "reuse": "p",
        **DIAGNOSTICS,
        "hcpair": "aW",
        "mixpair": "aZ",
        "mixseeds": "aZ",
        "bucketlive": "aZXO",
        "routepair": "a234",
        "routecheck": "a24",
        "routecold": "a24",
        "bucketcheck": "aO",
        "rankbase": "a",
        "sparsebase": "a",
        "sparsepair": "aV",
        "prefill": "o",
        "cold": "aq",
        "coldproof": "aq",
        "proof": "m",
        "screen": "abcd",
        "smoke": "au",
        "held": "au",
    }.get(args.suite, "au")
    if (
        not ks
        or len(set(ks)) != len(ks)
        or len(ks) > 4
        or set(ks) - VARIANTS
        or (set(ks) & set("lt") and args.suite != "followup")
        or (args.suite == "routepair" and ks != "a234")
        or (args.suite in ("routecheck", "routecold") and ks != "a24")
        or (
            args.suite not in ("routepair", "routecheck", "routecold")
            and set(ks) & set("234")
        )
        or (args.suite == "bucketlive" and ks != "aZXO")
        or (args.suite == "bucketcheck" and ks != "aO")
        or (args.suite not in ("bucketlive", "bucketcheck") and set(ks) & set("XO"))
        or ("Z" in ks) != (args.suite in ("mixpair", "mixseeds", "bucketlive"))
        or (args.suite in ("mixpair", "mixseeds") and ks != "aZ")
        or ("W" in ks) != (args.suite == "hcpair")
        or (args.suite == "hcpair" and ks != "aW")
        or (args.suite == "sparsepair" and ks != "aV")
        or (
            "V" in ks
            and (
                ks != "aV"
                or args.suite not in ("sparsepair", "daily", "quality", "complete")
            )
        )
        or (args.suite in ("sparsebase", "rankbase") and ks != "a")
        or (args.suite == "paircheck" and ks != "aP")
        or (args.suite in ("mixed", "mixedtrace") and ks != "ars")
        or (
            "s" in ks
            and args.suite not in ("mixed", "mixedtrace")
            and (args.suite != "daily" or ks != "as")
        )
        or (
            set(ks) & set("ryn")
            and args.suite not in ("series", "refcheck", "local", "mixed", "mixedtrace")
        )
        or ("q" in ks and args.suite not in ("cold", "coldproof"))
        or (args.suite in ("cold", "coldproof") and ks != "aq")
        or ("o" in ks) != (args.suite == "prefill")
        or (args.suite == "prefill" and ks != "o")
        or ("p" in ks) != (args.suite in ("moe", "reuse"))
        or (args.suite in ("moe", "reuse") and ks != "p")
        or (args.suite in DIAGNOSTICS and ks != DIAGNOSTICS[args.suite])
        or (
            args.suite not in DIAGNOSTICS and set(ks).intersection(DIAGNOSTICS.values())
        )
        or ("x" in ks) != (args.suite == "profile")
        or ("x" in ks and ks != "x")
        or (args.suite == "proof" and ks not in ("m", "g", "P"))
        or (
            "P" in ks
            and args.suite != "proof"
            and (
                ks != "aP"
                or args.suite
                not in (
                    "held",
                    "audit",
                    "quality",
                    "complete",
                    "context",
                    "daily",
                    "paircheck",
                    "smoke",
                )
            )
        )
    ):
        parser.error("Invalid variant list")
    if args.suite == "local":
        if ks not in ("a", "e", "r", "y", "n"):
            parser.error("Local batches need one explicit variant a, e, r, y or n")
        args.prompts = read_prompts(sys.stdin)
    if set(ks) & RC_VARIANTS and not (args.wheel or args.download_rc):
        parser.error("RC2 requires --wheel PATH or --download-rc")
    idx = MODEL_DIR / "model.safetensors.index.json"
    if not idx.is_file():
        parser.error(
            "Set --model-dir to the directory containing model.safetensors.index.json"
        )
    if hashlib.sha256(idx.read_bytes()).hexdigest() != INDEX:
        raise ValueError("Checkpoint index changed")
    parts = set(json.loads(idx.read_text())["weight_map"].values())
    if not parts or not all((MODEL_DIR / part).is_file() for part in parts):
        parser.error("Missing local weight shards")
    with tempfile.TemporaryDirectory(prefix="qwen4-lab-") as tmp:
        ROOT = P(tmp)
        with contextlib.chdir(ROOT):
            execute(ks, args)


def execute(ks, args):
    if set(ks) & RC_VARIANTS:
        whl = args.wheel or ROOT / "rc.whl"
        if not args.wheel:
            subprocess.run(
                [
                    "/usr/bin/curl",
                    "-fLsS",
                    "--max-time",
                    "120",
                    "--retry",
                    "2",
                    WHEEL,
                    "-o",
                    str(whl),
                ],
                check=True,
            )
        if hashlib.sha256(whl.read_bytes()).hexdigest() != SHA:
            raise ValueError("Wheel digest mismatch")
        with zipfile.ZipFile(whl) as z:
            z.extractall(ROOT / "rc")
    children = []
    cold = args.suite if args.suite in ("cold", "coldproof") else ""
    if args.suite in ("sparsebase", "sparse", "sparseedge"):
        cold = "cold"
    if args.boundary:
        cold = "boundary"
    try:
        for k in ks:
            launch(
                k,
                children,
                proof=args.suite == "proof",
                cold=cold,
                cycles="routes"
                if args.route_trace
                else "1"
                if args.cycle_trace
                else "0",
                sample_probe=k == "s" and args.suite == "daily",
                route=args.suite
                if args.suite in ("routepair", "routecheck", "routecold")
                else None,
            )
        if args.suite == "local":
            local_batch(ks, args.prompts)
        elif args.suite == "audit":
            for suite in ("held", "quality", "complete", "context"):
                run(suite, ks)
        else:
            run(args.suite, ks, args.reuse_round)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    if os.environ.get("Q4_TEMP_WORKER") in VARIANTS and sys.argv[1:2] == ["serve"]:
        worker(os.environ["Q4_TEMP_WORKER"])
    else:

        def stopped(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, stopped)
        benchmark()
