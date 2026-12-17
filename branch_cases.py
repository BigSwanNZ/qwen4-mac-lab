"""Fresh, deterministic single-request tasks for proposal coverage."""

import random

from cases import code_contract


def jobs():
    yield (
        (
            "lantern",
            "一串灯每隔 6 秒闪一次，另一串每隔 14 秒闪一次。两串灯在零秒同时闪过。在接下来 210 秒内（含第 210 秒，不含零秒），同时闪几次？只输出阿拉伯数字。",
            True,
        ),
        1536,
        "5",
    )
    yield (
        (
            "palette",
            "Sort these names by ascending length, breaking ties in alphabetical order. Return only the comma-separated lowercase names without spaces. amber, red, teal, gold, magenta, ash, mint",
            False,
        ),
        256,
        "ash,red,gold,mint,teal,amber,magenta",
    )
    yield (
        (
            "relay",
            "用中文为刚接触消息队列的工程师解释一个温度传感器在断网重连后怎样安全补发数据。写约 400 字，给出具体的序号示例，说明确认丢失、重复发送和去重的处理方法。",
            False,
        ),
        1536,
        ("序号", "确认", "去重"),
    )
    yield (
        (
            "orbits",
            "Two probes start together on a circular track of length 840 metres. They travel in the same direction at constant speeds of 11 and 18 metres per second. How many metres will the slower probe have covered at their next meeting? Return only the integer.",
            True,
        ),
        1536,
        "1320",
    )
    yield (
        (
            "ledger",
            "Write a Python class StepLedger with default constructor parameter limit=17. Keep a running sum of the last limit integer steps. Include push, total, reset and __len__. Operations must be O(1). Include type hints and at least four unittest test methods. Return only Python source.",
            False,
        ),
        2048,
        ("StepLedger", 17, ("push", "total", "reset", "__len__")),
    )
    yield (
        (
            "ice",
            "请给初中生讲解为什么冰能浮在水上，举例说明同样质量的水结冰后体积怎样改变，再说明湖面结冰对鱼类有什么影响。正文约 300 字，要明确用到密度、体积、湖面和鱼这四个词。",
            True,
        ),
        2048,
        ("密度", "体积", "湖面", "鱼"),
    )
    yield (
        (
            "tiles",
            "A rectangular mosaic uses 13 rows of 19 square tiles. All the tiles around its outside edge are blue and every remaining tile is white. Return just the number of white tiles as digits.",
            True,
        ),
        1536,
        "187",
    )
    rng = random.Random(168112)
    rows = [
        f"样品 {i:04d} 序列 {rng.randrange(125000, 999999)} 批号 {rng.randrange(140, 999)} 已归档。"
        for i in range(1, 526)
    ]
    ids = [28, 374, 509]
    prompt = (
        "模拟岩芯档案\n"
        + "\n".join(rows)
        + "\n请依次逐字摘录样品 0028、0374 和 0509 的三条完整记录，每行一条，不添加解释或代码围栏。"
    )
    yield ("cores", prompt, False), 256, [rows[i - 1] for i in ids]


def score(name, text, expected):
    if name == "ledger":
        return code_contract(text, expected)
    if name == "cores":
        return text.strip().splitlines() == expected
    if isinstance(expected, str):
        return text.strip() == expected
    return len(text.strip()) >= 180 and all(word in text for word in expected)


def secondary_check(name, text, expected):
    """Post-hoc check for presentation differences. Never replace the strict score."""
    if isinstance(expected, str):
        import re

        answer = re.sub(r"^\*\*(.+)\*\*$", r"\1", text.strip())
        answer = re.sub(r"^\\boxed\{(.+)\}$", r"\1", answer)
        answer = re.sub(r",\s+", ",", answer)
        return answer == expected
    return score(name, text, expected)
