# Routed Q6 reads and earlier shared-expert execution

**Keep the [dynamic draft head and paired mixer](launch-and-drafts.md) as a lab control. Retire the new expert schedule.** On a fresh six-prompt screen with reversed order, the control gained 10.33% median paired generation and saved 7.19% of total waiting time over stock. Adding the new shared-expert kernel changed generation by **−0.07% against that control**. Its 0.074 ms advantage on cloned verifier chains did not translate into a meaningful improvement in real requests. Do not deploy either path.

The bottleneck experiment explains why another Q6 unpacking rewrite has low priority. Across 40 layers, restoring packed data and affine reads without the routed dot products added **2.366 ms** to a saved-output control. Replacing those checked reads with the full math added just **0.348 ms** in a direct paired comparison. The previous estimate of the remaining generation gap was 1.754 ms per active draft window. These measurements include dependencies and overlap. They cannot separate memory stalls from every instruction cost.

## A new request screen

[Workloads](../overlap_cases.py) · [Gated implementation](../overlap_path.py) · [Four-arm results](../evidence/routepair.ndjson)

One 512 GiB M3 Ultra, Qwen4-35B-A3B-oQ6e-mtp, oMLX 0.8.5, MLX 0.32.5 and fixed depth three. No engine upgrade. Each suite used the shared resource guard, isolated workers, no prefix cache and one active request. Weight bits, precision, target verification and acceptance rules, thinking settings and sampling parameters stayed fixed. The approximate draft vocabulary applies to greedy proposals only.

The first warmup used stock sampling in every process. In this experiment the second regular 90-token greedy warmup activated the corresponding kernels, so it measured first use. It was capped and kept separate from natural completions. This differs from the prior screen, which first activated kernels on a scored short task. Warmup times below exclude checkpoint loading and the preceding sampled warmup. Process and driver caching can affect setup. The six tasks were run twice with rotated and reversed worker order. This is one development set. The two passes do not qualify as independent confirmation.

| Worker | Greedy warmup, s | Median TTFT, s | Median tok/s | Paired rate vs stock | Faster | 12 requests, s | Saved | With greedy warmup, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a · stock | 0.687 | 0.110 | 184.13 | — | — | 42.951 | — | 43.639 |
| 2 · dynamic drafts and paired mixer | 0.614 | 0.115 | 205.06 | +10.33% | 12/12 | 39.862 | 7.19% | 40.476 |
| 3 · shared expert alongside top-k | 0.891 | 0.110 | 183.90 | −0.09% | 5/12 | 42.942 | 0.02% | 43.834 |
| 4 · both | 0.811 | 0.120 | 206.36 | +10.76% | 12/12 | 39.847 | 7.23% | 40.658 |

Time to first token and generation rates are per-arm medians. Rate changes are medians of within-pair ratios minus one. Wall time sums local HTTP requests through response decoding. Savings use the ratio of sums. Compare workers 4 and 2 within the same pair to isolate the new contribution. Subtracting the two rate changes in the table would give the wrong answer.

| Task, two passes | Stock / 2 / 4 wall seconds | 2 vs stock, rate | 4 vs 2, rate | 4 vs 2, time saved |
|---|---|---:|---:|---:|
| Page digits, thinking | 1.483 / 1.329 / 1.348 | +13.53% | −1.78% | −1.47% |
| Unpacked lamps | 0.582 / 0.545 / 0.536 | +9.13% | +1.90% | +1.54% |
| Rolling mean in Python | 9.283 / 8.555 / 8.416 | +8.83% | +1.67% | +1.62% |
| Seasons, thinking | 15.247 / 13.709 / 13.829 | +11.43% | −0.88% | −0.88% |
| Log backlog | 5.558 / 4.965 / 4.957 | +12.58% | +0.27% | +0.16% |
| 13,589-token retrieval | 10.798 / 10.760 / 10.760 | +5.09% | −0.87% | −0.004% |

* Worker 4 beat worker 2 in 6/12 paired rates. Their wall savings were +0.25% on the first pass and −0.18% on the second. On code and prose, 2 saved 9.50% against stock and 4 saved 9.59%. Short replies after warmup saved 9.29% and 8.75%. Retrieval median TTFT was 5.03, 5.03 and 5.02 seconds for a, 2 and 4. Both retrieval passes reproduced the three specified lines.
* All four workers produced identical normalized full messages, reasoning and completion lengths, stops and strict scores across 12 pairs. Each produced 5,498 tokens, including 2,018 reasoning tokens. The only normalization removes generated tool call IDs before hashing the sorted message. Workers a and 3 used 1,946 cycles. Workers 2 and 4 used 1,970 with 1,862 dynamic selections and 1,894 paired mixer windows each. Worker 4 used the new kernel on the same 1,894 target windows, 75,760 layer calls. The warmups also agreed on message and length.
* Each arm passed 10/12 strict checks. The page count was 252. The lamps answer gave the correct remainder 5 with additional explanation. The Python check accepts one code fence and checks syntax and structure. Static review found a bounded deque, running total and size-two test with 10, 8, 2 giving 5. No generated program was executed. The seasons answer described tilt, sun angle, day length and opposite seasons.
* **Shared answer defect.** The logs answer passed keyword and length checks, yet said a buffer filled at 100 seconds and subsequently reached 95% at 120 seconds. At the stated constant input rate and zero drain before throttling, the 80% threshold would be reached after 80 seconds. Once throttling starts the later times require another rate assumption. The claimed recovery time also lacked a drain rate. Matching output preserves this baseline defect. Visible responses were inspected locally after timing without blind grading.

### Sampling bypass

Two arithmetic prompts at temperature 1, top-p 0.95 and top-k 20 used four matched seeds per prompt, followed by two unseeded draws per prompt. Every candidate bypassed all experimental paths during sampling. All eight same-seed full messages matched across four arms. Each scored 3/8 with 130 tokens, 37 cycles and 0.080 s median first token. Median rates were 180.08 / 177.05 / 176.34 / 179.91 tok/s and total times 1.412 / 1.424 / 1.426 / 1.413 s in a / 2 / 3 / 4 order. Four ink counts were correct with extra text. One shared error used 358 for 21 × 17 and returned 329 instead of 328.

Across the four unseeded draws, scores were 2 / 2 / 1 / 2, tokens 62 / 61 / 100 / 58 and total times 0.717 / 0.709 / 0.845 / 0.648 s. Median first token stayed 0.080 s. Median rates were 136.52 / 132.60 / 197.03 / 148.41 tok/s. The additional strict miss was extra explanation. These small unmatched responses provide no estimate of acceleration or general quality.

## How much time went to routed reads?

[Combined trajectory](../evidence/combinedtrace.ndjson) · [Read controls](../read_probe.py) · [Measurements](../evidence/readcost.ndjson) · [Paired chain](../joint_probe.py)

The eight [development prompts](../branch_cases.py) matched all stock output hashes and scores with 2,665 generated tokens and 742 reasoning tokens. Both the combined reference and diagnostic workers passed 6/8 strict checks. Dynamic selections changed the trajectory from 913 to 922 cycles. We required the new trajectory hashes, 11 copy cycles, 491 rejections, 898 paired mixer windows and 893 dynamic selections on both replays. Reference, read and overlap workers took 19.261 / 96.373 / 57.595 s with 0.110 / 0.115 / 0.115 s median first token and 211.79 / 13.18 / 24.97 tok/s. Timings include instrumentation and cannot establish a direct speed gain.

Each of 14 live sites at cycles 0, 67 and 173 where present supplied cloned target and MTP caches. The measured chain runs a four-row verification, commits a controlled one-draft prefix, submits real dynamic proposals before rollback, executes the dependent four-row target and commits fully. Both targets run the paired mixer. Only the first target gets the expert intervention. Each arm is compared within the same shuffle, taking medians within sites then over sites. Proofs also cover 0, 2 and 3 accepts for the joint read, stride and full controls. The original live call always runs without these substitutions.

The shared Q8 expert, live top-eight routes and scores, BF16 down partials and mixture arithmetic remain in place. The gate control copies the stored activated routed outputs. Down controls read stored per-slot BF16 partials and still execute the original combination. Capture checks them against the original forward. All arms retain the installed group geometry. Each tile writes a 32-bit receipt depending on a live input, route and tile index. Tag uses only that receipt and saved routed results. Meta adds scales and biases, words reads packed Q6 without metadata, and read consumes both. Stride visits six bytes per lane per 256 input elements and counts affine reads in each of eight lanes. Full keeps the actual math and adds the tag. Aligned controls use 32-bit words. Each receipt covers four output rows.

| Paired chain saving vs unhooked combined path, ms | Tag | Meta | Words | Read | Stride | Full |
|---|---:|---:|---:|---:|---:|---:|
| Gate/up | 2.060 | 1.888 | 0.470 | 0.301 | 0.239 | 0.002 |
| Down | 0.977 | 0.821 | 0.268 | 0.118 | 0.131 | 0.002 |
| Both | 2.712 | 2.540 | 0.657 | 0.342 | 0.338 | 0.010 |

The native chain took 25.704 ms and interception alone saved 0.014 ms. Direct paired differences for both stages gave +2.032 ms for packed reads versus tag, +0.327 ms for adding metadata to packed reads, and +0.020 ms for stride versus aligned reads. The full result versus stride was +0.321 ms. These effects are non-additive. Checksum instructions, copies, caches and overlap are present. These are sensitivity tests, without physical DRAM counters or an exact isolated unpack time. A bit-plane rewrite by itself has little measured headroom here.

Four seeded shuffles and their reversals produced 2,240 timed chains. State and proposal checks covered 87,696 arrays, with 78,400 additional local comparisons. The worker explicitly evaluated and checked 1,610,219,520 per-tile receipts including proofs against independent MLX reductions of the full tensors at the actual expert IDs. Checksums use modular addition and can collide. Offline tests enumerate every lane offset and verify coverage and carries on synthetic words. No expert IDs, sums, token sequences, answers or weights are published.

## Overlap trials

[Kernel construction](../overlap_probe.py) · [Dependent timings](../evidence/overlap.ndjson)

All variants use the same installed dot loops, order, rounding, top-k selection and mixture reduction. We separated the shared expert's gate and up projection into a 513-element output per row and bound it to the down kernel alongside the 4,096 routed features. Ordered adds a dependency on routing. Early issues independent work from the verifier input, with actual overlap left to the runtime. Logits puts shared work in the same launch as the BF16 router projection. Top-k instead places it beside the top-eight selection. The routed work still waits for the real IDs.

| Schedule | Decision, ms | Chain, ms | Paired saving, ms | Faster sites |
|---|---:|---:|---:|---:|
| Native combined | 11.978 | 25.828 | — | — |
| Interception only | 11.968 | 25.820 | −0.005 | 6/14 |
| Ordered | 11.967 | 25.777 | 0.022 | 9/14 |
| Early | 11.962 | 25.787 | 0.051 | 11/14 |
| Fused with logits | 12.006 | 25.857 | −0.031 | 3/14 |
| Fused with top-k | 11.922 | 25.757 | 0.074 | 12/14 |

Six shuffles and their reversals produced 1,008 timed chains. Proofs included 54,432 state and draft arrays and 66,640 local comparisons of inputs, router logits, IDs, scores, routed and shared hidden outputs and final mixtures. Reference logits were recomputed from the captured input with the original router. All four variants passed all four acceptance lengths. The best variant saved 0.033 ms versus ordered on a direct comparison. It was selected for the live trial above.

## Regression checks

[Three-worker results](../evidence/routecheck.ndjson) · [Longest input repeat](../evidence/routecold.ndjson)

Three new workers repeated the active greedy warmup before 39 known tasks. Each row shows a / 2 / 4. Setup took 0.685 / 0.618 / 0.937 seconds. Including this warmup, the entire suite took 59.064 / 56.794 / 57.686 seconds.

| Cases | Median TTFT, s | Median tok/s | Wall, s | Rate 4 vs 2 | Time saved 4 vs 2 |
|---|---|---|---|---:|---:|
| 30 short and tool tasks | 0.110 / 0.110 / 0.110 | 159.96 / 171.05 / 169.54 | 10.708 / 10.462 / 10.666 | −0.76% | −1.96% |
| 6 complete replies | 0.100 / 0.100 / 0.100 | 196.46 / 212.79 / 217.76 | 20.928 / 19.007 / 18.758 | +1.15% | +1.31% |
| 3 cold retrievals | 8.290 / 8.290 / 8.290 | 202.34 / 207.83 / 204.54 | 26.742 / 26.707 / 27.325 | −0.93% | −2.31% |

All messages agreed. All three workers passed 23/30 short checks and 3/3 retrievals. The same four balance and three filtering tasks failed. The six naturally stopped replies contained 3,904 tokens, including 2,506 reasoning tokens. These replies were unscored. Spot checks found the correct 109.44 square metres, four extra boards and eight-day critical path, with extra lines on the area question. All six rates improved with the new schedule over 2 on this subset. The gain failed to generalize to the new tasks and the other regression groups.

At 10,596 / 22,206 / 35,598 input tokens, worker 4 took 4.217 / 8.683 / 14.425 s versus worker 2 at 4.216 / 8.687 / 13.804 s. On the longest input worker 4 slowed to 85.61 tok/s, with 13.48 s to first token, compared with 207.83 tok/s and 13.41 s for worker 2. We preserved the outlier and repeated just this input in fresh processes in orders 2, 4, a then a, 4, 2.

Both repeats matched every arm's original output, token and activation counts. The extreme delay did not recur. Median first-token times were 13.415 / 13.405 / 13.400 seconds, rates 201.56 / 208.33 / 194.98 tok/s and total times 27.645 / 27.587 / 27.648 s. Worker 4 remained slower than 2 on both repeats, by 6.35% median paired generation and 0.22% total time. This small follow-up leaves the cause of the original delay unresolved.

The temporary shell wrapper for the four-arm screen reported a quoting error in its final line-count step after the benchmark had written all 100 records. We verified 26 completions per worker including the first unrecorded sampling warmup, all 100 expected rows in order, the full matching and bypass checks, and an empty benchmark error log. The wrapper is separate from the benchmark and the commands below.

## Recompute and reproduce

Run `python3 -B read_report.py` and `python3 -B -m unittest discover -s tests -v` offline. The report checks the public prompts, trajectories, proof counts, matched responses and coverage. It validates the extra cold runs against the initial trial. Hash equality is required for matched seeds only. The public files retain synthetic names, hashes, counts, scores and timings.

Hardware trials require the [trusted installation](../README.md), enough available memory for four simultaneous workers on the fresh screen, an idle host, the existing shared lock directory and an empty private output directory. Run each suite separately under the guard. A resource skip exits with status 75. Preserve unexpected mismatches for investigation.

```sh
set -e
: "${STATE:?Set the shared experiment state directory}"
: "${OUT:?Set a private results directory}"
mkdir -p "$OUT"
for spec in combinedtrace:M readcost:0 overlap:1 routepair:a234 routecheck:a24 routecold:a24
do
  suite=${spec%:*}
  python3 -B guarded_run.py --state-dir "$STATE" -- --allow-model-code \
    --suite "$suite" --variants "${spec#*:}" > "$OUT/$suite.ndjson"
done
python3 -B read_report.py --directory "$OUT"
```

Only temporary workers receive these patches. Closing them restores the stock path. The [next experiment](../ROADMAP.md) will measure how many routed reads could be avoided before committing to another live candidate.
