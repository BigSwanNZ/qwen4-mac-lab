"""Four-arm screen including the first active 90-token greedy warmup."""

import json
from pathlib import Path
from random import Random

ARMS = "a234"
CONTROL = "a24"
EXTRA = {
    "a": (),
    "2": ("bucket", "hc"),
    "3": ("shared",),
    "4": ("bucket", "hc", "shared"),
}
WARM = ("setup", "写一篇关于高层建筑材料追踪的文章，要求不少于1200字。", True)
SHORT = ("pages", "lamps")
EXTENDED = ("mean", "seasons", "timeout")
COLD = "parcels"


def jobs():
    yield (
        (
            "pages",
            "一本书连续编页码，从第 1 页到第 120 页，总共印了多少个数字？只输出阿拉伯数字。",
            True,
        ),
        1536,
        "252",
    )
    yield (
        (
            "lamps",
            "A shipment has 48 lamps. Seven lamps fail inspection. We pack the rest into full cartons of six. How many lamps remain unpacked? Return digits only.",
            False,
        ),
        256,
        "5",
    )
    yield (
        (
            "mean",
            "Write Python source for a RollingMean class with a default window size of 13. Implement append, mean, clear and __len__ with amortized O(1) operations, no unbounded storage, and None for an empty mean. Include four or more unittest methods. With a window of two, check that appending 10, 8, 2 yields a final mean of 5. Return only source code.",
            False,
        ),
        2048,
        ("RollingMean", 13, ("append", "mean", "clear", "__len__")),
    )
    yield (
        (
            "seasons",
            "请给初中生写约 350 字的科普短文，为什么一月份新西兰是夏天而中国是冬天？解释地轴倾斜、太阳高度角和昼长的作用，说明这个现象能否用地球与太阳之间的距离解释。使用地轴、太阳高度角、昼长这三个词。",
            True,
        ),
        2048,
        ("地轴", "太阳高度角", "昼长"),
    )
    yield (
        (
            "timeout",
            "写一份约 380 字的工程说明，给维护日志采集服务的新同事讲清楚如何限制积压。举一个上游一直写入、下游停机 3 分钟的具体例子，要求用上背压、缓冲区、丢弃、告警四个词，交代恢复方法和无法保证的事情。",
            False,
        ),
        1536,
        ("背压", "缓冲区", "丢弃", "告警"),
    )
    rng = Random(892230)
    rows = [
        f"包裹 {i:04d} 目的地 {rng.randrange(510000, 990000)} 箱号 {rng.randrange(180, 970)} 已装车。"
        for i in range(1, 502)
    ]
    prompt = (
        "模拟装车单\n"
        + "\n".join(rows)
        + "\n按 0035、0249、0480 的顺序逐字照抄这三条完整记录。每行一条，不加任何其他文字。"
    )
    yield (COLD, prompt, False), 256, [rows[i - 1] for i in [35, 249, 480]]


def plan():
    for rep in range(2):
        for i, (task, n, expected) in enumerate(jobs()):
            order = ARMS[i % 4 :] + ARMS[: i % 4]
            for k in order if not rep else order[::-1]:
                yield task, n, expected, rep, True, k
    for rep in range(6):
        for i, (name, prompt, answer) in enumerate(
            (
                (
                    "sample-ink",
                    "有 25 盒墨水，每盒 18 瓶，送出 65 瓶。还剩多少瓶？只输出数字。",
                    "385",
                ),
                (
                    "sample-glass",
                    "There are 21 racks of 17 glasses. We remove 29 glasses. How many remain? Respond with digits only.",
                    "328",
                ),
            )
        ):
            task = (name, prompt, False)
            if rep < 4:
                task = (*task, dict(seed=75242 + 2 * rep + i))
            start = (rep + i) % 4
            order = ARMS[start:] + ARMS[:start]
            for k in order if not rep % 2 else order[::-1]:
                yield task, 192, answer, rep, False, k


def checked(one, key, *args, **kwargs):
    tags = EXTRA[key]
    try:
        for tag in tags:
            Path(key, tag + "-on").touch()
            Path(key, tag + "-results").unlink(missing_ok=True)
        r = one(key, *args, **kwargs)
        for tag in tags:
            r[tag] = json.loads(Path(key, tag + "-results").read_text())
        return r
    finally:
        for tag in tags:
            Path(key, tag + "-on").unlink(missing_ok=True)


def run(one, record):
    from branch_cases import score

    for task, n, expected, rep, greedy, k in plan():
        r = checked(one, k, task, n, rep, greedy=greedy)
        name = {"mean": "ledger", COLD: "cores"}.get(task[0], task[0])
        r["ok"] = score(name, r["msg"].get("content") or "", expected)
        record("routepair", r)


def control_plan():
    from bucket_cases import control_plan as original

    for j, (task, n, answer, rep, greedy, _) in enumerate(list(original())[::2]):
        i = j % len(CONTROL)
        seq = CONTROL[i:] + CONTROL[:i]
        for k in seq if j % 2 == 0 else seq[::-1]:
            yield task, n, answer, rep, greedy, k


def cold_plan():
    from cases import cold_document

    task, answer = cold_document(1316)
    for r, order in enumerate(("24a", "a42")):
        for k in order:
            yield task, 256, answer, r, True, k


def controls(one, record, suite="routecheck"):
    from cases import verify

    jobs = cold_plan if suite == "routecold" else control_plan
    for task, n, answer, rep, greedy, k in jobs():
        r = checked(one, k, task, n, rep, greedy=greedy)
        if n == 128:
            r["ok"] = verify(r["msg"], task[0], answer) and r["finish"] in (
                "stop",
                "tool_calls",
            )
        elif n == 256:
            r["ok"] = (r["msg"].get("content") or "").strip().splitlines() == answer
        record(suite, r)
