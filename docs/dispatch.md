# Verifier submission, expert reads and a cooperative Metal mixer

**Keep the installed path.** A two-row Q8 kernel for residual writes, normalization and projection helped at all 14 replay sites when combined with the paired up projection. On six fresh tasks in two orders, median paired decode rose **2.61%**. Total time fell from **40.051 to 39.413 seconds** across 12 naturally completed pairs, a **1.59%** reduction. Initial use was costly. The 25% and 15% goals remain open. We also rejected delayed graph submission and a family of shared Q6 expert kernels.

All runs used one M3 Ultra, Qwen4-35B-A3B-oQ6e-mtp, oMLX 0.8.5, MLX 0.32.5 and fixed depth three. Each suite used the shared resource guard and temporary worker storage, two stock warmups, no prefix cache, one active request at a time and unchanged thinking, precision and target verification. Engine upgrade contribution is zero by design.

## New requests

[Workload](../mixer_cases.py) · [Greedy guard](../hc_path.py) · [Request pairs](../evidence/mixpair.ndjson) · [Matched random streams](../evidence/mixseeds.ndjson)

Two isolated workers alternated who went first within each prompt, reversing on the second pass. Only Z used the selected pairteams kernel and the earlier two-row up kernel. Time to first token and rate are arm medians. Rate changes are medians of within-pair ratios minus one. Wall times add both passes. Positive savings mean less waiting.

| Task | First token, s | Stock → Z, tok/s | Rate change | Wall, s | Wall saved | Active windows |
|---|---|---|---:|---|---:|---:|
| Bus count | 0.085 → 0.085 | 187.81 → 145.57 | −22.25% | 0.607 → 0.786 | −29.48% | 24 |
| Library shelves, thinking | 0.110 → 0.105 | 201.46 → 206.15 | +2.34% | 1.153 → 1.130 | +1.95% | 56 |
| Rolling maximum in Python | 0.120 → 0.125 | 207.76 → 213.81 | +2.91% | 11.737 → 11.402 | +2.85% | 670 |
| Shadows, thinking | 0.115 → 0.120 | 189.19 → 194.72 | +2.92% | 10.062 → 9.787 | +2.73% | 554 |
| Photo recovery procedure | 0.105 → 0.105 | 132.85 → 136.26 | +2.57% | 7.116 → 6.945 | +2.40% | 424 |
| 11,971-token sensor log | 4.375 → 4.375 | 252.17 → 255.40 | +1.28% | 9.376 → 9.362 | +0.15% | 12 |
| All greedy pairs | 0.110 → 0.115 | 194.01 → 199.64 | +2.61% | 40.051 → 39.413 | +1.59% | 1,740 |

* Faster generation in 11/12 pairs. Pass medians were +2.13% and +2.62%. The first Z request ran at 100.82 vs 189.68 tok/s, taking 0.489 vs 0.297 seconds. The repeat ran at 190.31 vs 185.94. The first measurement includes kernel setup, whose individual cost was not timed. The two short tasks together took 8.89% longer. The six longer code and prose replies took 28.916 → 28.135 seconds, saving 2.70%. A repeated order reversal on the same questions counts as one screening set.
* Both workers produced 5,580 tokens including 1,356 reasoning tokens. All 12 pairs agreed on normalized full message hashes, stop conditions, token and reasoning counts, cycles and automated checks. Each worker passed 8/12 checks. Both exact-number tasks produced the right numbers, 22 and 756, with extra explanation or formatting. The original strict failures stand. All three records matched exactly on both retrieval passes.
* The Python check only tests syntax and structure. Inspection found a **shared correctness defect** in the matching answer. Absolute positions index a deque after left eviction. With window 2 and values 3, 2, 1, the stored position 1 points at 1 instead of the maximum 2. No generated program was executed. The shadow calculation gave 10 metres. Prose checks cover required terms and length. This is a limited review, without blind grading. Visible answers were inspected locally from a temporary copy of the recorder after timing. The public files contain no answer text.
* Activation requires singleton greedy four-row target verification, no copy drafts and sufficient distance to alignment. Every active window used 81 down and 81 up replacements, 140,940 of each in total. The remaining 102 greedy windows bypassed both. The original proposer, partial commit and continuation stayed in place.

### Sampling

The kernel stayed off for every sampled request at temperature 1, top-p 0.95 and top-k 20. In eight independent pairs over two questions, exact scores were 8/8 vs 4/8. Four response pairs matched. Z had three extra-format answers and one incorrect calculation. Token totals were 24 vs 93, median first token 0.080 vs 0.085 seconds, rates 81.50 vs 80.76 tok/s and total time 0.982 vs 1.328 seconds. Independent draws leave the cause of a score difference uncertain.

A separate test started fresh workers, activated the candidate with one greedy pair and then applied 16 distinct matching seeds per question. All **32/32** sampled response hashes, lengths, cycles and checks matched. Both scored 30/32 with 142 tokens. First token was 0.085 vs 0.080 seconds, rates 81.17 vs 80.94 tok/s and times 4.140 vs 4.161 seconds. The 45 candidate-side sampled cycles all stayed on stock. This tests bypass after activation. It establishes no sampled acceleration or general quality guarantee.

## Where did the time go?

[Submission policies](../dispatch_probe.py) · [Matrix inventory and route counts](../traffic.py) · [Measurements](../evidence/dispatch.ndjson)

The [previous budget](branch-budget.md) requires about 3.364 ms saved per ordinary window at fixed progress. Each replay copies real caches at cycles 0, 67 and 173 where present, over [eight development tasks](../branch_cases.py). The four-row target computes greedy decisions. A controlled one-draft commit on the copy generates a genuine two-position fold and two further head steps. Draft submission precedes target rollback. The next stock target consumes the proposals and commits fully. Copies, proofs and setup sit outside the timers. All three replay suites use this [dependent chain](../joint_probe.py). No replay returns a token to the live request.

Each site uses four seeded shuffles and their reversals. Deltas pair arms within each block, then take medians within sites and across sites. Negative deltas are faster. A forward submission interval ends when the first call returns to Python. It overlaps device work. The remaining interval ends after greedy selection and hidden-state evaluation. Decision time is the sum within a trial. Independently reported medians need not add up.

| First target policy | Explicit async calls | Submit, ms | Remaining, ms | Decision, ms | Full chain, ms | Paired change, ms |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 18 | 6.723 | 5.611 | 12.388 | 28.365 | 0 |
| Hold until evaluation | 0 | 3.264 | 12.809 | 16.151 | 32.149 | +3.740 |
| Every sixth layer starting at index 0 | 7 | 6.384 | 6.315 | 12.732 | 28.702 | +0.385 |
| Every layer | 40 | 7.117 | 5.266 | 12.451 | 28.501 | +0.079 |
| Wrapper only | 18 | 6.814 | 5.567 | 12.385 | 28.312 | −0.011 |
| Pause before layer 20 | 18 | 9.775 | 3.848 | 13.686 | 29.579 | +1.284 |
| Pause before layer 38 | 18 | 9.746 | 2.615 | 12.410 | 28.368 | +0.036 |

Stock submits after zero-based layers 0 through 5, then 6, 9, …, 39. Hold, burst and per-layer dispatch each lost on all 14 sites. The inserted 2 ms sleeps lasted 3.010 and 3.011 ms. Relative to the wrapper, the delay cost 1.319 ms in the middle and 0.015 ms near the end. The overlap leaves little reason to optimize Python submission alone. The 12.809 ms remaining on a fully constructed forward includes evaluator and greedy work. It cannot be interpreted as GPU time alone. A development attempt encountered two explicit evaluations during first-use sparse setup. A disposable stock warmup at every site now precedes proof. Proof counted zero explicit synchronous evaluations or synchronizations during the forward for every policy.

### Logical storage

The worker checked each loaded projection's shape, packing, group size, dtype and bytes. The table assigns one read per dense matrix, including the router, with different degrees of expert sharing. Each selected expert includes both Q6 gate/up and down. There were 902 ordinary windows and 11 copy windows. Across 36,080 layers the 1,280 expert slots per ordinary window averaged 1,011.4 distinct layer-expert choices within adjacent pairs, or 799.8 across all four rows. An average of 394.3 choices recurred across the 890 immediate transitions without crossing copies or requests.

| Read model | Weights, MB | Scales, MB | Biases, MB | Total, MB | Stream equivalent, ms |
|---|---:|---:|---:|---:|---:|
| Target, distinct across four rows | 4,223.07 | 148.35 | 148.35 | 4,519.77 | 6.209 |
| Target, distinct within adjacent pairs | 4,722.25 | 169.15 | 169.15 | 5,060.55 | 6.952 |
| Target, all slots | 5,355.95 | 195.55 | 195.55 | 5,747.05 | 7.895 |
| Three draft calls, 32 total slots | 1,762.60 | 55.62 | 55.62 | 1,873.84 | 2.574 |

The four-row model includes 2,044.28 MB routed experts, 1,073.73 MB gated delta projections, 540.34 MB vocabulary, 363.76 MB hyper-connections, 303.60 MB sparse projections, 129.85 MB shared experts, 41.94 MB routers and 22.28 MB PLE projections. The three draft vocabulary reads alone account for 1,621.03 MB. Embedding lookups, convolution, normalization, activations, KV traffic and scratch are excluded.

For calibration each sample times eight dependent reads of the same 508,559,360-byte packed vocabulary buffer. Metal checksums over 1,024-word segments matched independent MLX sums. Median throughput over 72 samples was 727.97 decimal GB/s. Caches, launch and reduction costs affect the result. The table gives scale estimates only. There are no hardware DRAM counters or hard latency bounds here. The gap between all slots and four-row sharing amounts to about 1.69 ms of streaming, already below the full budget.

## Two Metal implementations

[Q6 expert kernels](../down_rows.py) · [Expert measurements](../evidence/downrows.ndjson) · [Q8 mixer kernels](../mixer_rows.py) · [Mixer measurements](../evidence/mixer.ndjson)

For each four-channel output tile the Q6 implementation elects the earliest slot of each selected expert by a SIMD mask. It reuses packed data and affine metadata across matching rows, preserves the native dot order and combines the shared expert with the original mixture reduction. Two-row and four-row groups use 18 and 20 SIMD groups. A separate implementation writes 36 × 2,048 BF16 partials before reduction. Both split arms also share gate/up across four rows. Every chain includes routing, gate/up, down and reduction.

| Expert path | Paired change, ms | Faster sites of 14 |
|---|---:|---:|
| Wrapper | −0.020 | 8 |
| Four-row layout without sharing | +0.138 | 0 |
| Two-row down | +0.087 | 3 |
| Four-row down | +0.570 | 0 |
| Two-row gate/up and down | +0.309 | 0 |
| Four-row gate/up and down | +1.263 | 0 |
| Split reduction, no down sharing | +0.796 | 0 |
| Split reduction, shared down | +0.976 | 0 |

The second implementation targets the 81 hyper-connections. Instead of the earlier [separate normalization launch](joint-cost.md), each team of 256 threads applies the pending residual, computes stream RMS in the installed order and stages BF16 activations. SIMD groups can then read every team's tile within the same launch. One output strip per group writes each residual and normalized element once. The earlier paired up kernel is enabled only on the final two arms below.

| Mixer path | Rows / teams / outputs per SIMD group | Paired change, ms | Faster sites of 14 |
|---|---|---:|---:|
| Wrapper only | — | +0.027 | 5 |
| Single row | 1 / 1 / 2 | −0.085 | 12 |
| Narrow | 2 / 1 / 1 | −0.084 | 11 |
| Shared | 2 / 1 / 2 | −0.094 | 13 |
| Wide | 2 / 1 / 4 | +0.025 | 6 |
| Two teams | 2 / 2 / 1 | −0.206 | 14 |
| Two teams, wider output | 2 / 2 / 2 | −0.127 | 14 |
| Four rows | 4 / 2 / 1 | +0.079 | 2 |
| Shared plus paired up | 2 / 1 / 2 | −0.280 | 14 |
| Two teams plus paired up | 2 / 2 / 1 | −0.392 | 14 |

The last arm reduced median first decision from 12.446 to 12.011 ms. Its paired chain saving covers about 12% of the required 3.364 ms. Retain it as a composition control in the lab. The data do not justify an installation.

### Coverage and reproduction

| Diagnostic | Timed chains | State and draft comparisons | Local comparisons | Outer median TTFT, s | Outer median tok/s | Outer total, s |
|---|---:|---:|---:|---:|---:|---:|
| Prior plain worker | — | — | — | 0.110 | 195.09 | 20.857 |
| Submission | 784 | 18,144 | 0 | 0.115 | 32.21 | 48.936 |
| Expert down | 1,008 | 72,576 | 64,400 | 0.115 | 21.72 | 65.084 |
| Mixer | 1,232 | 114,912 | 415,954 | 0.115 | 16.34 | 81.365 |

All diagnostics matched the original eight request hashes and trajectory hashes across 913 live cycles, 2,665 tokens, 742 reasoning tokens and 6/8 strict checks. Outer times include all replay overhead. Bit checks cover 104 arrays at each of two commits, proposals, three distributions and four MTP cache arrays. The five sharing variants of expert down and all nine mixer variants also passed the remaining commit lengths 0, 2 and 3. Expert proofs include routed inputs, IDs, scores, intermediate features and mixture outputs. Mixer proofs exclude unused final injection padding. Timing arrays in nanoseconds cover submission, remaining work to decision, draft submission and remaining work through dependent commit. A fifth field in the submission suite records the pause already inside the first interval.

Run `python3 -B dispatch_report.py` and `python3 -B -m unittest discover -s tests -v` offline. The report checks the synthetic inputs, fixed baseline, earlier trajectory hashes, guarded coverage and proof counts. The published measurements contain hashes, timings, public task names and aggregate counters. No local weights, expert IDs, caches, response text or machine paths are needed.

For new trials, use the trusted runtime and checkpoint in the [setup instructions](../README.md). Set STATE to the existing shared lock directory and OUT to an empty private directory. Paired tests need memory for two workers. Run serially on an idle machine.

```sh
set -e
: "${STATE:?Set the shared experiment state directory}"
: "${OUT:?Set a private results directory}"
mkdir -p "$OUT"
for spec in dispatch:A downrows:C mixer:I mixpair:aZ mixseeds:aZ
do
  suite=${spec%:*}
  python3 -B guarded_run.py --state-dir "$STATE" -- --allow-model-code \
    --suite "$suite" --variants "${spec#*:}" > "$OUT/$suite.ndjson"
done
python3 -B dispatch_report.py --directory "$OUT"
```

Exit the temporary workers to remove all patches. Use stock variant a in ordinary suites. The experimental paths are restricted to the listed suites.
