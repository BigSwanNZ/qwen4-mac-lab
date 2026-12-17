"""Unseen greedy prompts and separate stochastic bypass controls for HC trials."""

from random import Random


def jobs():
    yield (
        (
            "fences",
            "一段长 198 米的直路两侧每隔 9 米各放一盏灯，两端都放。两侧一共多少盏？只输出十进制整数。",
            False,
        ),
        192,
        "46",
    )
    yield (
        (
            "barrels",
            "Three vats hold 24, 36 and 54 litres. All liquid is poured into identical bottles filled to the brim. No mixing vats, no leftovers. Using the largest possible whole litre bottle, how many bottles are needed in total? Give only the integer.",
            True,
        ),
        1536,
        "19",
    )
    yield (
        (
            "queue",
            "Write only Python source for a class EventShelf. Use a default capacity of 23. Store unique strings in insertion order. Implement add, discard, oldest and __len__. Re-adding a key leaves its position unchanged. Evict the oldest key on overflow. Use collections.OrderedDict. Include at least four unittest test methods.",
            False,
        ),
        2048,
        ("EventShelf", 23, ("add", "discard", "oldest", "__len__")),
    )
    yield (
        (
            "sound",
            "为科学课写约 360 字，讲清楚为何远处打雷时先看到闪电，随后才听到雷声。请使用光速、声速、距离这三个词，并用相隔 6 秒的具体例子演示如何估算。",
            True,
        ),
        2048,
        ("光速", "声速", "距离"),
    )
    yield (
        (
            "reserve",
            "向后端开发者解释电商购物车在限时占用商品时怎样避免超卖。请用具体的两个顾客和一件商品举例，正文约 450 字，包括库存、过期、重试、幂等这四个词。",
            False,
        ),
        1536,
        ("库存", "过期", "重试", "幂等"),
    )
    rng = Random(2218125)
    data = [
        f"浮标 {i:04d} 信标 {rng.randrange(100001, 999999)} 频段 {rng.randrange(120, 800)} 已标定。"
        for i in range(1, 409)
    ]
    prompt = (
        "模拟海洋观测表\n"
        + "\n".join(data)
        + "\n按 0061、0213、0391 的顺序逐字列出对应的完整记录，每行一条，不加解释或代码围栏。"
    )
    yield ("buoys", prompt, False), 256, [data[i - 1] for i in (61, 213, 391)]


def plan():
    for rep in range(2):
        for i, (task, n, expected) in enumerate(jobs()):
            for k in "aW" if (rep + i) % 2 == 0 else "Wa":
                yield task, n, expected, rep, True, k
    for rep in range(4):
        for i, task in enumerate(
            (
                (
                    "sample-area",
                    "A rectangular floor measures 17 m by 14 m. Give its area in square metres. Output only the number in digits.",
                    False,
                ),
                (
                    "sample-trays",
                    "有 9 个托盘，每盘 14 个杯子，打破了 7 个。还剩多少个杯子？只输出阿拉伯数字。",
                    False,
                ),
            )
        ):
            for k in "aW" if (rep + i) % 2 == 0 else "Wa":
                yield task, 192, ("238", "119")[i], rep, False, k


def score(name, text, expected):
    from branch_cases import score as check

    return check({"queue": "ledger", "buoys": "cores"}.get(name, name), text, expected)
