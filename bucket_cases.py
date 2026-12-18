"""Independent prompt screen with separate mixer, dynamic draft and joint arms."""

from random import Random
from pathlib import Path
import json

ARMS = "aZXO"
SHORT = ("bridge", "trains")
EXTENDED = ("minimum", "eclipse", "notices")
LONG = "meters"
EXTRA = {"Z": ("hc",), "X": ("bucket",), "O": ("bucket", "hc"), "a": ()}


def jobs():
    yield (
        (
            "bridge",
            "一座长 320 米的步行桥，两侧都装栏杆。每侧每隔 8 米立一根柱子，两端都要立柱。两侧一共多少根柱子？只输出十进制整数。",
            False,
        ),
        192,
        "82",
    )
    yield (
        (
            "trains",
            "A train 210 metres long passes a point in 14 seconds. It travels at constant speed and takes 63 seconds to clear a tunnel from first entry to last exit. How long is the tunnel in metres? Give only the integer.",
            True,
        ),
        1536,
        "735",
    )
    yield (
        (
            "minimum",
            "Write Python source only. Define SlidingMin with a default window size of 11, methods push, minimum, clear and __len__. Use a monotone deque for amortized O(1) operations. Return None if empty. Include four or more unittest methods. Test eviction using a window of two and consecutive pushes of 1, 2 and 3, when the minimum must be 2.",
            False,
        ),
        2048,
        ("SlidingMin", 11, ("push", "minimum", "clear", "__len__")),
    )
    yield (
        (
            "eclipse",
            "给刚学天文的中学生写一篇约 350 字的短文，解释为什么月食不是每个月都会发生，说明月球轨道平面与黄道面的关系。使用满月、交点、地影这三个词，并解释一次月食为什么能被多个国家的人看到。",
            True,
        ),
        2048,
        ("满月", "交点", "地影"),
    )
    yield (
        (
            "notices",
            "为产品工程师写一份约 400 字的设计说明，解释怎样避免用户重复收到同一封发货通知。请用一次具体的超时重试举例，说明消息队列、幂等键、重试和日志的作用，明确第三方不提供查询接口时的限制。",
            False,
        ),
        1536,
        ("消息队列", "幂等键", "重试", "日志"),
    )
    rng = Random(613237)
    rows = [
        f"水表 {i:04d} 读数 {rng.randrange(160000, 990000)} 分区 {rng.randrange(150, 980)} 已复核。"
        for i in range(1, 474)
    ]
    prompt = (
        "模拟抄表单\n"
        + "\n".join(rows)
        + "\n按 0047、0239、0456 的顺序逐字列出对应的三条完整记录，每行一条，不加解释或代码围栏。"
    )
    yield (LONG, prompt, False), 256, [rows[i - 1] for i in (47, 239, 456)]


def order(i, rep):
    j = i % len(ARMS)
    seq = ARMS[j:] + ARMS[:j]
    return seq[::-1] if rep % 2 else seq


def plan():
    for rep in range(2):
        for i, (task, n, answer) in enumerate(jobs()):
            for key in order(i, rep):
                yield task, n, answer, rep, True, key
    for rep in range(6):
        for i, (name, text, answer) in enumerate(
            (
                (
                    "sample-cans",
                    "有 18 箱饮料，每箱 24 罐，取出 29 罐后剩余多少罐？只输出阿拉伯数字。",
                    "403",
                ),
                (
                    "sample-crates",
                    "A store has 16 crates containing 23 toys each. It gives away 45 toys. How many are left? Answer with digits only.",
                    "323",
                ),
            )
        ):
            task = (name, text, False, dict(seed=300781 + rep * 2 + i))
            for key in order(i + rep, rep):
                yield task, 192, answer, rep, False, key


def control_plan():
    from cases import COMPLETE, quality_cases, cold_document

    for j, (task, answer) in enumerate(quality_cases()):
        for key in "aO" if j % 2 == 0 else "Oa":
            yield task, 128, answer, 0, True, key
    for j, task in enumerate(COMPLETE):
        for key in "Oa" if j % 2 == 0 else "aO":
            yield task, 2048, None, 0, True, key
    for j, rows in enumerate((390, 820, 1316)):
        task, answer = cold_document(rows)
        for key in "aO" if j % 2 == 0 else "Oa":
            yield task, 256, answer, 0, True, key


def run(one, record, *, control=False):
    from branch_cases import score
    from cases import verify

    suite = "bucketcheck" if control else "bucketlive"
    jobs = control_plan if control else plan
    files = [
        Path(key, tag + "-on")
        for key, tags in EXTRA.items()
        if not control or key == "O"
        for tag in tags
    ]
    try:
        for marker in files:
            marker.touch()
        for task, n, expected, rep, greedy, key in jobs():
            paths = {tag: Path(key, tag + "-results") for tag in EXTRA[key]}
            for p in paths.values():
                p.unlink(missing_ok=True)
            row = one(key, task, n, rep, greedy=greedy)
            if control:
                if n == 128:
                    row["ok"] = verify(row["msg"], task[0], expected) and row[
                        "finish"
                    ] in ("stop", "tool_calls")
                elif n == 256:
                    row["ok"] = (
                        row["msg"].get("content") or ""
                    ).strip().splitlines() == expected
            else:
                name = {"minimum": "ledger", LONG: "cores"}.get(task[0], task[0])
                row["ok"] = score(name, row["msg"].get("content") or "", expected)
            for tag, p in paths.items():
                row[tag] = json.loads(p.read_text())
            record(suite, row)
    finally:
        for marker in files:
            marker.unlink(missing_ok=True)
