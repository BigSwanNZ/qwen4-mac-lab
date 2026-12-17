"""Validate synthetic trajectories and estimate extra work on the stock windows."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median

from benchmark import INDEX
from branch_cases import jobs
from branch_replay import BINS, REPS, SITES, WIDTHS, order
from compare import digest
from rollback_report import BASE, require, validate
from verifier_budget import ARMS, schedule

SUITES = ("rankbase", "ranktrace", "rank", "moebudget")
TRACE = {"trajectory_sha256", "queued", "copies", "rejections"}
EXTRA = {"hist", "gains", "prices", "costs", "counts", "ties", "shifted", "secondary"}


def natural(x):
    return type(x) is int and x >= 0


def vector(xs, n):
    return type(xs) is list and len(xs) == n and all(map(natural, xs))


def check_request(job, base, trace, probe, budget):
    task, limit, expected = job
    for row, suite, k in zip((base, trace, probe, budget), SUITES, "aTRB", strict=True):
        validate(row, base, suite, k, 0, [] if k == "a" else ["branch"])
    require(
        base["name"] == task[0]
        and base["case_sha256"] == digest(task)
        and base["greedy"] is True
        and base["think"] is task[2]
        and base["checkpoint_index"] == INDEX
        and base["policy"] is None
        and re.fullmatch("[a-f0-9]{64}", base["comparable_sha256"])
        and base["finish"] == "stop"
        and type(base["ok"]) is bool
        and all(
            natural(base[key]) for key in ("p", "g", "rea", "n", "cycles", "cached")
        )
        and 0 < base["cycles"] < base["g"] < base["n"] == limit
        and base["p"] > 0
        and base["cached"] == 0
        and base["rea"] < base["g"]
        and (base["rea"] > 0) == base["think"],
        "Unexpected baseline",
    )
    t = trace["branch"]
    b = probe["branch"]
    aux = budget["branch"]
    require(
        set(aux) == TRACE | {"budget"}
        and all(aux[k] == t[k] and type(aux[k]) is type(t[k]) for k in TRACE),
        "Changed budget trace",
    )
    require(
        set(t) == TRACE
        and set(b) == TRACE | EXTRA
        and re.fullmatch("[a-f0-9]{64}", t["trajectory_sha256"])
        and all(t[key] == b[key] and type(t[key]) is type(b[key]) for key in TRACE)
        and all(natural(t[key]) for key in TRACE - {"trajectory_sha256"})
        and t["queued"] == base["g"] - 1
        and t["copies"] < base["cycles"]
        and t["rejections"] <= base["cycles"]
        and type(b["secondary"]) is bool
        and (not base["ok"] or b["secondary"])
        and (isinstance(expected, str) or b["secondary"] == base["ok"]),
        "Trajectory, answer check or length changed",
    )


def check_counts(b, n):
    c = Counter(b["counts"])
    kinds = {"copy", "terminal", "forced", "full", "reject"}
    hist = b["hist"]
    gains = b["gains"]
    require(
        isinstance(b["counts"], dict)
        and set(c) <= kinds | {"excluded_rejects"}
        and all(map(natural, c.values()))
        and sum(c[k] for k in kinds) == n
        and c["copy"] == b["copies"]
        and c["terminal"] <= 1
        and 1 <= c["terminal"] + c["copy"]
        and c["excluded_rejects"] <= c["copy"] + c["forced"] + c["terminal"]
        and c["reject"] + c["excluded_rejects"] == b["rejections"]
        and natural(b["shifted"])
        and b["shifted"] <= c["forced"]
        and len(hist) == 3
        and all(vector(x, len(BINS) + 1) for x in hist)
        and sum(map(sum, hist)) == c["reject"]
        and vector(b["ties"], 3)
        and all(x <= sum(y) for x, y in zip(b["ties"], hist))
        and vector(gains, 4)
        and sum(gains) == n - c["copy"]
        and sum(gains[1:]) == hist[0][0],
        "Missing window, rank or fork",
    )
    fixed = 4 * c["full"] + sum((i + 1) * sum(row) for i, row in enumerate(hist))
    other = c["copy"] + c["terminal"] + c["forced"]
    require(
        fixed + other <= b["queued"] <= fixed + 5 * other + 4 * c["copy"],
        "Impossible number of queued tokens",
    )
    require(len(b["costs"]) == 4, "Missing cost groups")
    for group, size in zip(b["costs"], gains, strict=True):
        require(
            len(group) == size
            and all(vector(v, 3) and 0 < v[0] < v[1] and v[2] > 0 for v in group),
            "Invalid shadow timing",
        )


def prices(b, n):
    require(
        [p["site"] for p in b["prices"]] == [i for i in SITES if i < n],
        "Incomplete target replay",
    )
    result = []
    for trial in b["prices"]:
        require(
            set(trial) == {"site", "costs", "differences"}
            and natural(trial["site"])
            and len(trial["differences"]) == 2
            and all(vector(d, 2) and not any(d) for d in trial["differences"]),
            "Changed state, prefix or dependent continuation",
        )
        rows = list(zip(order(), trial["costs"], strict=True))
        require(
            len(rows) == REPS * 3 and all(vector(v, 2) and min(v) > 0 for _, v in rows),
            "Invalid target timing",
        )
        reps = [dict(rows[i : i + 3]) for i in range(0, len(rows), 3)]
        first = {w: median(r[w][0] for r in reps) for w in WIDTHS}
        delta = {w: median(sum(r[w]) - sum(r[4]) for r in reps) for w in WIDTHS[1:]}
        result.append((first, delta))
    return result


def ms(x):
    return round(x / 1e6, 4)


def percent(x):
    return round(x * 100, 3)


def check_budget(records, n):
    expected = [[208, x] for x in (200, 200, 160, 200, 160, 80)]
    require(
        [r["site"] for r in records] == [i for i in SITES if i < n],
        "Missing MoE capture site",
    )
    out = []
    for r in records:
        require(
            set(r) == {"site", "proof", "times"}
            and natural(r["site"])
            and r["proof"] == expected
            and all(vector(x, 2) for x in r["proof"])
            and len(r["times"]) == len(ARMS) ** 2
            and all(vector(v, 3) and min(v) > 0 for v in r["times"]),
            "Missing or incorrect MoE probe",
        )
        rows = list(zip(schedule(r["site"]), r["times"], strict=True))
        reps = [dict(rows[i : i + len(ARMS)]) for i in range(0, len(rows), len(ARMS))]
        out.append(
            {
                arm: (
                    median(v[arm][0] for v in reps),
                    median(sum(v[arm][:2]) for v in reps),
                    median(sum(v["bare"]) - sum(v[arm]) for v in reps),
                    median(sum(v["mirror"]) - sum(v[arm]) for v in reps),
                )
                for arm in ARMS
            }
        )
    return out


def analyze(base_rows, traces, probes, budgets):
    total = Counter()
    histogram = [[0] * (len(BINS) + 1) for _ in range(3)]
    ties = [0] * 3
    gains = [0] * 4
    tasks = {}
    all_costs = []
    all_prices = []
    budget_sites = []
    required = []
    estimates = defaultdict(list)
    for job, a, t, r, bu in zip(
        jobs(), base_rows, traces, probes, budgets, strict=True
    ):
        check_request(job, a, t, r, bu)
        b = r["branch"]
        n = a["cycles"]
        check_counts(b, n)
        sites = prices(b, n)
        budget_sites.extend(check_budget(bu["branch"]["budget"], n))
        all_prices.extend(sites)
        total.update(b["counts"])
        total.update(
            dict(
                cycles=n,
                queued=b["queued"],
                rejections=b["rejections"],
                strict=int(a["ok"]),
                secondary=int(b["secondary"]),
                shifted=b["shifted"],
                completions=a["g"],
                reasoning=a["rea"],
            )
        )
        for i, row in enumerate(b["hist"]):
            for j, v in enumerate(row):
                histogram[i][j] += v
            ties[i] += b["ties"][i]
        for i, v in enumerate(b["gains"]):
            gains[i] += v
        costs = sum(b["costs"], [])
        all_costs.extend(costs)
        q = b["queued"]
        hits = b["hist"][0][0]
        extra = sum(i * v for i, v in enumerate(b["gains"]))
        total["extra"] += extra
        total["miss_cost_ns"] += sum(y + z for _, y, z in b["costs"][0])
        ns = q / a["t"] * 1e9
        required.append(ns * 0.2 / len(costs))
        delta = {w: median(d[w] for _, d in sites) for w in WIDTHS[1:]}
        choose = sum(x for x, _, _ in costs)
        head = sum(y for _, y, _ in costs)
        serial = sum(z for _, _, z in costs)
        # Reprice the same starts. No shifting of later windows, no serving claim.
        scenarios = {
            "stock": (0, 0),
            "free": (extra, 0),
            "one_row_proxy": (hits, choose + len(costs) * delta[5]),
            "three_row_proxy": (extra, head + len(costs) * delta[7]),
            "two_serial": (extra, head + serial),
            "perfect_tail_after_rank2_any_depth": (
                sum((3 - i) * row[0] for i, row in enumerate(b["hist"])),
                0,
            ),
        }
        units = {
            key: (ns + cost) / (q + advance)
            for key, (advance, cost) in scenarios.items()
        }
        for key, v in units.items():
            estimates[key].append(units["stock"] / v - 1)
        tasks[a["name"]] = dict(
            queued=q,
            cycles=n,
            eligible=b["counts"].get("reject", 0),
            rank2_root=hits,
            extra=extra,
            strict=a["ok"],
            secondary=b["secondary"],
            ttft=a["ttft"],
            rate=a["t"],
            wall=round(a["wall"], 4),
            ms_delta={w: ms(v) for w, v in delta.items()},
            ms_per_token={k: ms(v) for k, v in units.items()},
        )
    total["forks"] = len(all_costs)
    total["proof_arrays"] = len(all_prices) * 208 * 2
    total["timed_pairs"] = len(all_prices) * len(WIDTHS) * REPS
    total["sites"] = len(all_prices)
    budget = {
        arm: dict(
            host_ms=ms(median(site[arm][0] for site in budget_sites)),
            forward_ms=ms(median(site[arm][1] for site in budget_sites)),
            saved_ms=ms(median(site[arm][2] for site in budget_sites)),
            mirror_saved_ms=ms(median(site[arm][3] for site in budget_sites)),
            faster_sites=sum(site[arm][2] > 0 for site in budget_sites),
        )
        for arm in ARMS
    }
    return dict(
        budget=budget,
        required_ms=ms(median(required)),
        totals=dict(total),
        histogram=histogram,
        ties=ties,
        gains=gains,
        local_extra_pct=percent(total["extra"] / total["queued"]),
        missed_work_pct=percent(
            total["miss_cost_ns"] / sum(y + z for _, y, z in all_costs)
        ),
        shadow_median_ms=[ms(median(v)) for v in zip(*all_costs, strict=True)],
        first_ms={w: ms(median(f[w] for f, _ in all_prices)) for w in WIDTHS},
        paired_delta_ms={
            w: ms(median(d[w] for _, d in all_prices)) for w in WIDTHS[1:]
        },
        fixed_start_median_rate_pct={
            k: percent(median(v)) for k, v in estimates.items()
        },
        tasks=tasks,
    )


def read(directory):
    for suite in SUITES:
        yield [
            json.loads(x)
            for x in (directory / (suite + ".ndjson")).read_text().splitlines()
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BASE)
    print(
        json.dumps(
            analyze(*read(parser.parse_args().directory)), indent=2, allow_nan=False
        )
    )
