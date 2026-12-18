"""Fresh balanced pairs for the cooperative hyper-connection worker."""

from random import Random


def jobs():
    yield (
        (
            "steps",
            "有 17 个小组，每组 24 人，每辆车坐 19 人，至少需要几辆车？只输出一个整数。",
            False,
        ),
        192,
        "22",
    )
    yield (
        (
            "shelves",
            "A library can fill either 28 identical small shelves or 21 identical large shelves with the same set of books. A large shelf holds 9 more books than a small one. How many books are there? Output only the integer.",
            True,
        ),
        1536,
        "756",
    )
    yield (
        (
            "rolling",
            "Write Python source for a class RollingPeak. Its constructor takes a window size defaulting to 13. Implement append, peak, clear and __len__. Return the maximum of the most recent window on peak, or None if empty. Use a monotone deque and amortized constant time. Include at least four unittest test methods. Output only code.",
            False,
        ),
        2048,
        ("RollingPeak", 13, ("append", "peak", "clear", "__len__")),
    )
    yield (
        (
            "shadow",
            "给初中生讲解怎样利用影子测旗杆的高度，约 350 字。请使用相似三角形、影长、误差这三个词。举例演算，同一时刻一根 1.5 米的直杆影长 1.2 米，旗杆影长 8 米。",
            True,
        ),
        2048,
        ("相似三角形", "影长", "误差"),
    )
    yield (
        (
            "archive",
            "写一份约 400 字的操作说明，给负责数字照片存档的同事讲清楚怎样检验一次离线备份能否用于恢复。请包含校验、抽样、恢复、日志四个词，给出一次演练的例子。",
            False,
        ),
        1536,
        ("校验", "抽样", "恢复", "日志"),
    )
    rng = Random(1768827)
    rows = [
        f"站点 {i:04d} 编号 {rng.randrange(120000, 990000)} 通道 {rng.randrange(120, 990)} 已校准。"
        for i in range(1, 459)
    ]
    prompt = (
        "模拟传感器清单\n"
        + "\n".join(rows)
        + "\n请按 0031、0218、0449 的顺序逐字摘录三行完整记录，每行一条，不加解释或代码围栏。"
    )
    yield ("sensors", prompt, False), 256, [rows[i - 1] for i in (31, 218, 449)]


def plan():
    for rep in range(2):
        for i, (task, n, expected) in enumerate(jobs()):
            for k in "aZ" if (i + rep) % 2 == 0 else "Za":
                yield task, n, expected, rep, True, k
    for rep in range(4):
        for i, (task, expected) in enumerate(
            (
                (
                    (
                        "sample-bags",
                        "Each of 17 bags holds 16 marbles. We remove 5 marbles in total. How many remain? Give only the number in digits.",
                        False,
                    ),
                    "267",
                ),
                (
                    (
                        "sample-cards",
                        "每盒装 32 张卡片，13 盒共多少张？只用阿拉伯数字回答。",
                        False,
                    ),
                    "416",
                ),
            )
        ):
            for k in "aZ" if (i + rep) % 2 == 0 else "Za":
                yield task, 192, expected, rep, False, k


def score(name, text, expected):
    from branch_cases import score as check

    return check(
        {"rolling": "ledger", "sensors": "cores"}.get(name, name), text, expected
    )


def seeded_plan():
    """Activate both projections once, then match random streams on fresh workers."""
    task, n, expected = next(jobs())
    for k in "aZ":
        yield task, n, expected, 0, True, k
    samples = [
        (task, n, expected)
        for task, n, expected, rep, greedy, k in plan()
        if rep == 0 and not greedy and k == "a"
    ]
    for rep in range(16):
        for i, (task, n, expected) in enumerate(samples):
            info = dict(seed=184421 + rep * 2 + i)
            for k in "aZ" if (rep + i) % 2 == 0 else "Za":
                yield (*task, info), n, expected, rep, False, k
