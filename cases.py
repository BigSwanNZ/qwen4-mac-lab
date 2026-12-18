"""Synthetic scenarios for the local Qwen4 speed trial. No private prompts."""

import random

OPEN = [
    (
        "检测",
        "为生产主管写一份中文说明，讲清如何对照来料记录与检验报告追查一批不合格紧固件。给出两个容易误判的例子和纠正方法，至少一千字。",
        False,
    ),
    (
        "方案",
        "用中文写一份技术备忘录，比较事件溯源和直接更新数据库两种架构，分析如何做版本回退、审计、迁移和验证。给第一次设计业务系统的人看，至少一千字。",
        False,
    ),
    (
        "Python",
        "Write a Python module to read a CSV of part movements, reject malformed rows, and compute balances by SKU. Include at least eight unit tests and runnable examples. Output only code.",
        False,
    ),
    (
        "SQL",
        "Produce complete PostgreSQL DDL, indexes, sample rows, and six queries for a bill of materials with versioning, effective dates, and cycle checks. Include a recursive CTE. Return SQL only.",
        False,
    ),
    (
        "推理",
        "三台机器速度不同且必须轮流维护，如何在两周内生产四种订单？已知 A、B、C 每小时产量是 7、9、12，单台每天最多工作8小时，每连续工作三天需休息一天。订单量依次为500、400、380、550。给出可复核的排程或不可行性证明。",
        True,
    ),
    (
        "算法",
        "设计一个算法从数百万条变更记录里找出形成循环依赖的最小变更集合。区分精确解和近似解，给出伪代码、复杂度与反例。",
        True,
    ),
    (
        "核算",
        "某仓库初始有18件每件125元，依次入库40件单价127元、领用32件、入库20件单价132元、退回上次领用的6件、报废5件。按移动加权法逐步算出期末成本、数量与报废金额，退回按原领用成本，保留完整中间精度。",
        True,
    ),
    (
        "科学",
        "为什么同一组测量数据有时用平均数、有时用中位数更有意义？设计一个可复现实验说明离群点、样本量和测量误差的影响，给出计算过程和适用边界。",
        True,
    ),
]


def document(rows):
    r = random.Random(92837)
    return [
        f"仓位 {j:04d} 配件 {r.randrange(110000, 999999)} 状态已验收 批次 {r.randrange(110, 999)}。"
        for j in range(1, rows + 1)
    ]


def longjob(rows):
    data = document(rows)
    return (
        "context" + str(rows),
        "以下是模拟的仓库验收单。\n"
        + "\n".join(data)
        + "\n先逐字抄写第0017、%04d、%04d号仓位的三行记录，然后用中文撰写至少一千字的入库、验收与追溯办法，不要编造其他仓位。"
        % (rows // 2, rows - 9),
        False,
    )


def quality_cases():
    items = []
    for j in range(6):
        a, b, c = 18 + j, 34 + 2 * j, 9 + j
        items.append(
            (
                (
                    "余额" + str(j + 1),
                    f"仓库原有{a}个支架，收到{b}个，领用{c}个，盘点时发现2个报废不计入可用库存。可用多少？只返回整数，不要单位和标点。",
                    False,
                ),
                str(a + b - c - 2),
            )
        )
    for j in range(6):
        row = 23 + 11 * j
        prompt = (
            "按仓位从清单中查配件编号。只输出六位编号。\n"
            + "\n".join(document(84))
            + f"\n目标仓位 {row:04d}。"
        )
        items.append(
            (("查表" + str(j + 1), prompt, False), document(84)[row - 1].split()[3])
        )
    for j in range(6):
        code = "P-" + str(236 + 17 * j)
        qty = 13 + 6 * j
        prompt = f"只输出一个合法 JSON 对象，不要代码围栏，键为 sku 和 qty。货品 {code}，箱数 {qty}，批次 X{j + 5}。sku 用字符串，qty 用整数，忽略批次。"
        items.append((("结构" + str(j + 1), prompt, False), {"sku": code, "qty": qty}))
    for j in range(6):
        part = "M-" + str(170 + 13 * j)
        store = "B" + str(2 + 3 * j)
        schema = {
            "type": "function",
            "function": {
                "name": "query_stock",
                "description": "Look up stock for one part in one warehouse.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "part": {"type": "string"},
                        "warehouse": {"type": "string"},
                    },
                    "required": ["part", "warehouse"],
                    "additionalProperties": False,
                },
            },
        }
        prompt = f"请调用一次 query_stock 工具查询仓库 {store} 中零件 {part} 的库存。不要模拟调用，也不要输出说明。"
        items.append(
            (
                (
                    "工具" + str(j + 1),
                    prompt,
                    False,
                    {"tools": [schema], "tool_choice": "auto"},
                ),
                {"part": part, "warehouse": store},
            )
        )
    for j in range(6):
        vals = [41 + 5 * j, 93 - 4 * j, 37 + j, 82 + 3 * j, 28 - 2 * j, 63 + j]
        prompt = (
            "对数组 "
            + str(vals)
            + " 做两步操作，保留偶数，再按降序排列。只输出合法 JSON 整数数组，不要代码围栏。"
        )
        items.append(
            (
                ("筛选" + str(j + 1), prompt, False),
                sorted([x for x in vals if x % 2 == 0], reverse=True),
            )
        )
    return items


def verify(msg, name, answer):
    import json

    text = (msg.get("content") or "").strip()
    try:
        if name.startswith("工具"):
            tools = msg.get("tool_calls") or []
            if len(tools) != 1 or tools[0]["function"]["name"] != "query_stock":
                return False
            args = tools[0]["function"]["arguments"]
            return (json.loads(args) if isinstance(args, str) else args) == answer
        if isinstance(answer, str):
            return text == answer
        parsed = json.loads(text)
        return json.dumps(parsed, sort_keys=True) == json.dumps(answer, sort_keys=True)
    except (ValueError, TypeError, KeyError):
        return False


COMPLETE = [
    (
        "现场纪要",
        "请将以下内容整理成约180字的中文施工会议纪要，明确责任与未决事项，不要补事实。周四王工会复核5号图，李工负责盘点库存，目前缺12件。承运人未确认时间，现场要求周五前回复。",
        True,
    ),
    (
        "说明邮件",
        "Write a short English email to the warehouse supervisor. We counted 257 brackets on Monday, records show 275, and 12 are in quarantine. Ask the supervisor to reconcile these numbers by Wednesday. Do not assume whether quarantine is included. Use at most 100 words.",
        True,
    ),
    (
        "代码实现",
        "用 Python 实现函数 unique_keep_order(items)，输入为可哈希对象序列，按原顺序去重且不修改输入。给出3条能运行的 assert，最后用一句话说明复杂度。",
        True,
    ),
    (
        "材料用量",
        "一批板材每张长2400毫米、宽1200毫米，一共38张。总面积是多少平方米？按总面积的8%另加备料，应再买几张整板？用三行展示计算。",
        True,
    ),
    (
        "审查意见",
        "用中文列出三条最重要的数据校验规则，每条给一个例子。背景是采购订单含订单编号、物料编号、数量、单价与币种。回答控制在250字以内。",
        True,
    ),
    (
        "排期判断",
        "任务甲需要两天，乙和丙都要在甲结束后开始，分别需要三天和五天，丁在两者结束后开始，需要一天。人手不限，同时开工无成本。求最短总工期和关键路径，写出简短理由。",
        True,
    ),
]


def series():
    """Different jobs in each series, first request pays to seed the reference."""
    for family in ("records", "config", "code"):
        for i, label in enumerate(("cedar", "birch", "maple", "olive")):
            if family == "records":
                rows = [
                    f"{label}-{n + 1} {n * 5 + i + 13} {n * 3 + i + 4}"
                    for n in range(10)
                ]
                prompt = (
                    "把下面的仓库盘点数据按顺序转换成缩进两格的 JSON 数组。每行对应一个对象，"
                    "按顺序给出字段 stock_code、expected_quantity、counted_quantity、"
                    "quantity_variance（实盘减预期）、requires_review（有差异为 true）。"
                    "原表三列分别为编码、预期、实盘。只输出 JSON。\n" + "\n".join(rows)
                )
            elif family == "config":
                prompt = (
                    "Generate a Kubernetes Deployment and Service YAML for an internal "
                    f"web application named {label}, image registry.local/{label}:1.{i}, "
                    f"replicas {i + 2}, container port {8100 + i}, service port 80. "
                    "Include HTTP /health readiness and liveness probes, resource limits of "
                    "512Mi and one CPU and requests of 128Mi and 100m. Use the app label. "
                    "Use two spaces of indentation. Only YAML, no Markdown or commentary."
                )
            else:
                prompt = (
                    f"Write a complete Python class {label.title()}Queue for a bounded FIFO "
                    f"of strings. Use collections.deque, a default capacity of {32 + i}, "
                    "push, pop, peek, __len__, exceptions on overflow and underflow, type "
                    "annotations and five unittest test methods. Only code without fences."
                )
            yield (f"{family}-{i}", prompt, False)


def followup(n, i):
    """Same document, different question. The three requested records change."""
    rows = document(n)
    targets = (17 + i * 23, n // 2 - i * 7, n - 9 - i * 13)
    message = (
        f"以下为 {n} 行仓位验收记录。\n"
        + "\n".join(rows)
        + "\n逐字输出仓位 "
        + "、".join(f"{j:04d}" for j in targets)
        + " 的三行记录，顺序不变，不要说明、标题或代码围栏。"
    )
    return (f"doc{n}-{i}", message, False), [rows[j - 1] for j in targets]


def coding_series():
    """Frozen after the FIFO discovery run. No seed appears in later prompts."""
    for family in ("stack", "window"):
        for i, word in enumerate(("Granite", "Quartz", "Onyx", "Marble")):
            if family == "stack":
                name, value = word + "Stack", 45 + 3 * i
                spec = (
                    f"a stack of integers, with capacity defaulting to {value}. "
                    "Use a Python list. Provide push, pop, top, clear, and __len__. "
                    "Raise OverflowError on overflow, IndexError on underflow. "
                )
                methods = ("push", "pop", "top", "clear", "__len__")
            else:
                name, value = word + "Window", 13 + 2 * i
                spec = (
                    f"a moving window of floats of default width {value}. "
                    "Use a deque with automatic eviction. Provide add, mean, minimum, maximum, "
                    "and __len__. Raise ValueError when querying an empty window. "
                )
                methods = ("add", "mean", "minimum", "maximum", "__len__")
            prompt = (
                f"Implement a Python class called {name} for "
                + spec
                + "Include type hints, docstrings, and four unittest cases covering normal "
                "behavior and exceptions. Output the complete runnable source only, "
                "no markdown or explanatory text."
            )
            yield (f"{family}-{i}", prompt, False), (name, value, methods)


def code_contract(source, expected):
    """Check syntax and shape without executing generated code."""
    import ast

    name, value, methods = expected
    lines = source.strip().splitlines()
    if lines and lines[0].startswith("```") and lines[-1].strip() == "```":
        source = "\n".join(lines[1:-1])
    try:
        tree = ast.parse(source)
        compile(tree, "<generated>", "exec")
    except (SyntaxError, TypeError, ValueError, RecursionError):
        return False
    cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name), None
    )
    if not cls:
        return False
    functions = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    if not set(methods).issubset(functions) or "__init__" not in functions:
        return False
    init = functions["__init__"]
    has_default = any(
        isinstance(n, ast.Constant) and n.value == value
        for n in init.args.defaults + init.args.kw_defaults
    )
    tests = sum(
        isinstance(n, ast.FunctionDef) and n.name.startswith("test")
        for n in ast.walk(tree)
    )
    return has_default and tests >= 4


def cold_document(rows):
    """Identical document prefix across lengths, new question after all records."""
    data = document(rows)
    chosen = (23, rows // 2 - 7, rows - 13)
    content = (
        "仓位验收清单\n"
        + "\n".join(data)
        + "\n仅按给定次序逐字列出仓位 "
        + "、".join(f"{i:04d}" for i in chosen)
        + " 对应的三条完整记录，每行一条，不加说明或代码围栏。"
    )
    return (f"cold{rows}", content, False), [data[i - 1] for i in chosen]


def mixed_jobs():
    """New code, numeric records and unrelated prompts for reference control."""
    for i, label in enumerate(("Lime", "Flint", "Cobalt", "Pearl")):
        name, size = label + "Ring", 26 + 4 * i
        prompt = (
            f"Implement a Python class named {name}, a circular buffer of integers "
            f"with default capacity {size}. Use a fixed length list, overwrite "
            "the oldest entry on overflow, and raise IndexError on empty reads. "
            "Implement append, first, last, clear, __len__ and to_list in oldest-first order. "
            "Include type hints and four unittest test methods in the same file. "
            "Only return runnable Python source."
        )
        yield (
            (f"ring-{i}", prompt, False),
            (name, size, ("append", "first", "last", "clear", "__len__", "to_list")),
        )
    for i, label in enumerate(("Orchid", "Fern", "Willow", "Lotus")):
        records = [
            dict(
                item_id=f"{label}-{j:02d}",
                planned_units=24 + 3 * j + 2 * i,
                actual_units=11 + 2 * j + i,
                remaining_units=13 + j + i,
            )
            for j in range(1, 12)
        ]
        raw = "\n".join(
            f"{r['item_id']} {r['planned_units']} {r['actual_units']}" for r in records
        )
        prompt = (
            "将以下三列（编码、计划数量、实际数量）逐行转成缩进两格的 JSON 数组。"
            "每个对象依次包含 item_id、planned_units、actual_units、remaining_units。"
            "最后一个字段是计划数量减去实际数量。数量用整数。只输出 JSON，不要代码围栏。\n"
            + raw
        )
        yield (f"counts-{i}", prompt, False), records
    data = document(402)
    locations = (93, 188, 379)
    requests = [
        (
            "把下列名称按字母顺序排序，每行一个，保留大小写，不加编号。\nMango\nKiwi\nApricot\nCherry\nGrape\nBanana",
            "Apricot\nBanana\nCherry\nGrape\nKiwi\nMango",
        ),
        (
            "Only output the first twelve positive multiples of 6 separated by commas without spaces.",
            ",".join(str(6 * i) for i in range(1, 13)),
        ),
        (
            "以下是验收记录。\n"
            + "\n".join(data)
            + "\n依次逐字复制仓位 0093、0188、0379 的完整记录。只输出这三行，不加说明。",
            "\n".join(data[j - 1] for j in locations),
        ),
        (
            "把下面四组十六进制数转成十进制。只返回用空格分隔的四个整数，不加说明。\n2A 3C 10 FF",
            "42 60 16 255",
        ),
    ]
    for i, (prompt, expected) in enumerate(requests):
        yield (f"varied-{i}", prompt, False), expected


def score_mixed(text, expected):
    import json

    if isinstance(expected, tuple):
        return code_contract(text, expected)
    if isinstance(expected, list):
        try:
            value = json.loads(text)
        except ValueError:
            return False
        return value == expected and all(
            type(n) is int for r in value for k, n in r.items() if k != "item_id"
        )
    return text.strip() == expected


def reuse_jobs(jobs):
    """Four diagnostics including a new, naturally terminated numeric task."""
    for task in jobs[:2]:
        yield task, 192, None
    data = [f"rack-{i:02d} {310 + 7 * i}" for i in range(1, 17)]
    prompt = (
        "表格每行是编号和计划数量。每行输出编号、一个空格和计划数量加 9 的结果，保持顺序，不要标题或解释。\n"
        + "\n".join(data)
    )
    yield (
        ("racks", prompt, False),
        768,
        [f"rack-{i:02d} {319 + 7 * i}" for i in range(1, 17)],
    )
    rows = document(390)
    yield longjob(390), 192, [rows[i - 1] for i in (17, 195, 381)]


def pair_jobs():
    """Six fresh tasks for the chosen integrated four-row path."""
    yield (
        (
            "names",
            "仅输出下列单词按字母表顺序排序的结果。以逗号分隔，不要空格。\nzinc iris kiln coral reed birch oak",
            False,
        ),
        "birch,coral,iris,kiln,oak,reed,zinc",
    )
    yield (
        (
            "gaps",
            "Only return the successive differences of 5,12,18,29,36,47,49,53,61,78 as comma-separated integers without spaces.",
            False,
        ),
        "7,6,11,7,11,2,4,8,17",
    )
    yield (
        (
            "weeks",
            "列出 2024 年二月中的所有星期四日期。每行一个，格式 YYYY-MM-DD，不加标题或说明。",
            False,
        ),
        "\n".join(f"2024-02-{d:02d}" for d in (1, 8, 15, 22, 29)),
    )
    values = [f"kit-{i:02d} {54 + i} {29 - i}" for i in range(1, 14)]
    yield (
        (
            "kits",
            "每行依次是编号、预算和支出。按顺序逐行只输出编号、一个空格和剩余预算。不要标题。\n"
            + "\n".join(values),
            False,
        ),
        "\n".join(f"kit-{i:02d} {25 + 2 * i}" for i in range(1, 14)),
    )
    yield (
        (
            "tracker",
            "Implement a Python class called EventTracker. Maintain a count of events per string key, allowing at most 67 distinct keys by default, raising OverflowError if adding a new key would exceed this limit. Include add, discard, count, reset and __len__. Write four unittest test methods, with at least one testing overflow. Only return complete Python source.",
            False,
        ),
        ("EventTracker", 67, ("add", "discard", "count", "reset", "__len__")),
    )
    rows = document(428)
    yield (
        (
            "archive",
            "下面是仓库验收记录。\n"
            + "\n".join(rows)
            + "\n原样摘录仓位 0384、0113 和 0267。严格按所问顺序输出三行，不加说明。",
            False,
        ),
        "\n".join(rows[i - 1] for i in (384, 113, 267)),
    )


def sparse_jobs():
    """Two dense controls and sparse copy, generation and long-input probes."""
    yield (
        ("small_sum", "计算 313 加 254 再减 125。只输出一个整数。", False),
        64,
        ["442"],
    )
    task, expected = cold_document(70)
    yield task, 192, expected
    for n in (88, 255, 432):
        rows = document(n)
        selected = random.Random(92041 + n).sample(range(1, n + 1), 12)
        query = "，".join(f"{i:04d}" for i in selected)
        prompt = (
            "这是配件验收台账。\n"
            + "\n".join(rows)
            + "\n请按以下仓位编号的给定顺序逐字抄录对应的完整记录。每条一行，不加说明或标题。\n"
            + query
        )
        yield (f"pick{n}", prompt, False), 512, [rows[i - 1] for i in selected]
    data = document(390)
    yield longjob(390), 192, [data[i - 1] for i in (17, 195, 381)]
    for n in (1200, 2400):
        task, expected = cold_document(n)
        yield task, 192, expected
