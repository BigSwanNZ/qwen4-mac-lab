# Shared hyper-connection weights and the cost of a complete verification cycle

**Retain stock depth 3.** The new two-row Metal kernel saved 0.202 ms in a controlled target → draft → target replay. It ran in 1,696 real verification windows across 12 paired natural completions. Median paired generation rose **1.07%** and total time fell **0.80%**. Both fall short of the 25% and 15% goals. The measured result includes a substantial first-use loss. No service or engine upgrade is involved.

The experiment ran on one M3 Ultra with local Qwen4-35B-A3B-oQ6e-mtp, oMLX 0.8.5 and MLX 0.32.5. We kept the model, precision, target verification rules, thinking policy, sampling settings and original prompt schedule. Each suite ran under the resource guard and shared lock. Temporary workers ran two warmups without the experimental path. No prefix cache or overlapping requests.

## Real requests

[Six new prompts and two sampling checks](../hc_cases.py) · [Paired measurements](../evidence/hcpair.ndjson) · [Gated path](../hc_path.py)

The two greedy passes reversed worker order within every task. Times below sum both requests on each side. TTFT and throughput show per-arm medians. Changes in generation rate use the median of **paired ratios** minus one. The 12 pairs are two passes over six tasks and do not count as two independent rounds.

| Task | Median TTFT, s | Stock → paired rows, tok/s | Rate change | Wall, s | Wall saved | Active windows |
|---|---|---|---:|---|---:|---:|
| Two-sided fence | 0.090 → 0.090 | 186.60 → 153.76 | −17.57% | 0.660 → 0.791 | −19.83% | 28 |
| Bottle allocation, thinking | 0.115 → 0.115 | 226.80 → 228.88 | +0.92% | 1.178 → 1.161 | +1.40% | 56 |
| Ordered collection in Python | 0.120 → 0.120 | 214.41 → 217.20 | +1.30% | 10.033 → 9.908 | +1.25% | 572 |
| Sound and distance, thinking | 0.110 → 0.110 | 172.17 → 174.42 | +1.31% | 10.310 → 10.184 | +1.22% | 578 |
| Inventory reservation | 0.105 → 0.110 | 133.15 → 136.46 | +2.49% | 7.581 → 7.400 | +2.39% | 450 |
| 11,487-token buoy log | 4.210 → 4.210 | 234.34 → 232.66 | −0.73% | 9.128 → 9.135 | −0.08% | 12 |
| All greedy pairs | 0.110 → 0.110 | 200.63 → 201.56 | +1.07% | 38.890 → 38.579 | +0.80% | 1,696 |

* All 12 normalized response hashes, stop reasons, token counts, reasoning lengths, cycle counts and strict checks matched. Each arm generated 5,282 tokens including 1,422 reasoning tokens. The same two numeric prompts failed the exact-string check on both passes, leaving 8/12 strict passes per arm. This does not distinguish formatting from mathematical errors. Prose checks cover length and required terms. Python checks use syntax and class structure without executing generated programs. Both retrieval runs on each side matched all three records.
* Generation improved on 9/12 pairs. The first pass gained 0.48%, the second 1.28%. The first candidate request ran at 120.92 versus 186.97 tok/s. The repeat was 186.59 versus 186.23 tok/s. First use includes kernel setup. Its cost was not separately identified.
* The kernel applies only inside a singleton greedy four-row target forward. Copy windows and the four positions approaching cache alignment stay on stock. There were 96 excluded greedy windows. The worker checks 81 kernel calls per activated window, or 137,376 total. The draft and subsequent unverified rows never use an alternative proposer.
* Separately, four stochastic draws each on two short arithmetic tasks used temperature 1, top-p 0.95 and top-k 20. All candidate cycles bypassed the optimization. Scores were 7/8 stock and 8/8 with the bypass. Seven message pairs matched. Median TTFT was 0.085 s on both, rates were 79.88 and 78.81 tok/s and wall totals were 1.069 and 1.007 s. One longer baseline answer brought lengths to 42 versus 24 tokens. These small independent samples only check bypass. They provide no evidence of a quality or speed gain.

## What can move a full cycle?

[Dependent probe](../joint_probe.py) · [Timing and check counts](../evidence/joint.ndjson)

The [prior estimate](branch-budget.md) requires about 3.36 ms per ordinary window at unchanged progress. We reused 14 development sites across eight requests. Each site has a real four-row target input, a copy of the backbone cache and a separate MTP cache trimmed to its logical history. The first forward computes greedy target choices. A controlled one-draft commit forces the same two-token fold even on inputs where the live worker chose a different acceptance length. The stock proposer computes two further tail steps. It submits before rollback. A second, unmodified target verifies the new proposals and commits fully. Timers cover that whole chain through synchronization, excluding cache copies. No replay returns tokens to the live request.

The diagnostic precomputes selected intermediates on that exact input. MLX dependencies retain their live predecessors. Recurrent updates still write the speculative cache and use native rollback. The sparse intervention includes the fused input prologue, normalization, position preparation and output projection. Attention and cache updates remain live. Hyper-connections include pending residual writes and stream mixing. The vocabulary stages cover the target projection and the three subsequent draft projections separately.

| Exact precomputed values | First target, ms | Full chain, ms | Paired saving vs native, ms |
|---|---:|---:|---:|
| Native | 12.345 | 28.212 | 0 |
| Hooked control | 12.361 | 28.285 | −0.044 |
| Gated delta network input projections | 10.920 | 26.844 | 1.412 |
| Gated delta network output projections | 11.453 | 27.412 | 0.851 |
| Fused recurrent step | 11.672 | 27.585 | 0.668 |
| Sparse prologue and output | 11.700 | 27.616 | 0.639 |
| All 81 target hyper-connections | 8.503 | 24.397 | 3.897 |
| Target vocabulary | 11.585 | 27.521 | 0.741 |
| Draft vocabulary, fold | 12.384 | 27.573 | 0.698 |
| Draft vocabulary, first tail | 12.363 | 27.519 | 0.726 |
| Draft vocabulary, second tail | 12.388 | 27.552 | 0.715 |
| All three draft vocabulary calls | 12.397 | 26.525 | 1.792 |
| All four vocabulary calls | 11.613 | 25.721 | 2.565 |
| Gated delta and sparse projections together | 9.752 | 25.631 | 2.617 |
| Same projections and hyper-connections | 6.471 | 22.370 | 5.925 |
| Same projections, hyper-connections and all vocabulary calls | 5.724 | 19.748 | 8.554 |
| Entire target feed-forward stage | 8.036 | 23.933 | 4.388 |
| Feed-forward and all vocabulary calls | 7.286 | 21.299 | 6.996 |

Each site used five shuffled orders and their reversals. The table takes medians within sites, then across sites. Savings use paired full-chain differences. The 2,520 timed chains are separate from proof runs. All 54,432 state and draft comparisons and 17,724 predecessor comparisons passed bitwise. Each control includes 104 arrays at each target commit, the proposal vector, three distributions and four head cache arrays. Both replay suites matched the previous eight trajectory hashes and responses across all 913 live cycles. Replay overhead increased total diagnostic request times to 97.705 and 84.254 seconds, respectively.

The measurements overlap. The joint draft vocabulary saving is smaller than the sum of the three separate interventions. Even eliminating all four vocabulary projections would miss the budget on these fixed starts. The 8.554 ms joint opportunity would require recovering about 39% of that time in a real implementation. Precomputed values are unavailable to a serving engine.

## Q8 hyper-connections on Metal

[Kernel and controls](../hc_rows.py) · [Paired chain results](../evidence/hcrows.ndjson)

The target combines four 2,048-wide residual streams through a rank-256 mixer. For the up projection, one threadgroup processes two rows and 64 output channels, or four rows and 32 channels. The kernel uses the installed arithmetic helpers to apply each packed weight fragment across rows. It keeps the original 32 partial sums in order, the 16-bit activation conversion and the four-stream reduction. This changes logical loads. Hardware DRAM traffic was not measured.

The down alternative computes the residual and normalization once, then applies a separate shared Q8 projection with shorter dot fragments for injection. The native fused kernel repeats normalization within groups. The split version loses on this hardware.

| Four-row variant | Paired ms saved | Faster sites out of 14 |
|---|---:|---:|
| Hooks only | −0.044 | 1 |
| Four outputs per SIMD group in native down | −0.112 | 1 |
| Wider native up | −0.121 | 0 |
| Both native adjustments | −0.188 | 0 |
| Shared up, two / four rows | +0.202 / +0.208 | 14 / 14 |
| Shared up plus native down adjustment, two / four | +0.119 / +0.154 | 14 / 14 |
| Split down, two / four | −0.343 / −0.593 | 0 / 0 |
| Split down plus two-row up, two / four | −0.137 / −0.385 | 0 / 0 |
| Precomputed down / up, diagnostic only | +3.116 / +1.514 | 14 / 14 |

Each site used four shuffled orders and their reversals for 1,680 timed chains. Proofs compared all consumed outputs and predecessors, excluding the final mixer's unused injection padding. Both shared up kernels also passed the other three accepted-prefix lengths at all sites, for 63,504 state and draft comparisons plus 224,840 local comparisons in total. The two-row path was chosen in the short and long pilot before the complete replay results. The full four-row result was within 0.007 ms. Retire both paths on this setup.

An initial development check caught nine draft mixers and two draft attention projections in the target count. The probe now stops counting those stages after the target vocabulary call. Only corrected runs are used. All kernels are isolated to the benchmark workers. Exiting the worker restores the stock implementation.

## Cold prefill at the original 4,096-token step

[Phase probe](../cold_map.py) · [Six retrieval runs](../evidence/coldmap.ndjson)

The long task spent 4.21 seconds reaching its first token in the paired trial. We therefore profiled the full prefill of that input and a second, longer synthetic document. Each had an ordinary pass, a synchronized chunk pass in reverse task order and a pass with additional synchronization around layers and sparse operations. All six outputs matched their exact retrieval lines and every response hash matched within its task.

| Input tokens | Chunks | Plain TTFT / wall, s | Chunk TTFT / wall, s | Phase TTFT / wall, s | Plain decode rate |
|---|---:|---|---|---|---:|
| 11,487 | 3 | 4.22 / 4.593 | 4.33 / 4.690 | 4.61 / 4.963 | 226.14 |
| 35,598 | 9 | 13.40 / 13.821 | 13.84 / 14.239 | 14.63 / 15.034 | 194.22 |

The target took 4.288 and 13.756 seconds under chunk synchronization and 4.564 and 14.565 under layer synchronization. The layer measurements below are fractions of the latter, **including** nested draft priming. The draft starts one position behind the target. The last 2,829-row target block at the longer length used two sparse query windows per layer. All other blocks had one. The percentages leave unassigned time for other operations and barriers.

| Phase | 11,487 tokens | 35,598 tokens |
|---|---:|---:|
| Target experts | 32.96% | 31.85% |
| Target gated delta networks | 27.93% | 27.02% |
| Target sparse attention including projections | 20.67% | 23.20% |
| Target hyper-connections | 12.86% | 12.29% |
| Target PLE layer | 0.87% | 0.84% |
| Draft priming | 4.04% | 4.13% |

At 35,598 tokens the selected-key attention call took 2.112 seconds of the 3.379-second sparse block. Index scores and selection took 0.124 and 0.077 seconds. Those three are nested in the sparse total. Unlike the [earlier single-layer trace](cold-prefill.md), this probe covers all 40 target layers. A development pass stopped on nested head priming. The corrected probe records that interval inside the outer call and keeps the head's layers out of the backbone counters. The host return span includes device waits and the nested call.

The measurements prioritize expert and gated delta prefill work, together about 59% at the longer length. The barriers visibly increase latency. These fractions describe synchronized traces on one machine and cannot be applied directly to predict end-to-end gains.

## Reproduce

The public files contain synthetic task identifiers, hashes, operation counts, check results and timings. Recompute with `python3 -B joint_report.py` and `python3 -B -m unittest discover -s tests -v`. The report uses the previous branch experiment for the trusted workload and trajectory controls. The [new replay evidence](../evidence/joint.ndjson) contains four elapsed nanosecond intervals per timing, in the [published order](../joint_probe.py). They cover forward submission, the remaining wait through greedy target selection, draft submission and the remaining work through continuation. Submission and device work overlap. The published HC probe also uses a deterministic shuffled order. Outer request fields use seconds and tokens per second.

Use a compatible trusted Mac runtime and checkpoint as described in the [README](../README.md). Set STATE to the common experiment lock directory and OUT to a new private directory. The two-worker paired test needs room for two models. Keep hardware tests serial. The guard skips busy hosts.

```sh
set -e
: "${STATE:?Set the shared experiment state directory}"
: "${OUT:?Set a new private results directory}"
mkdir -p "$OUT"
for spec in joint:J hcrows:H hcpair:aW coldmap:Y
do
  suite=${spec%:*}
  python3 -B guarded_run.py --state-dir "$STATE" -- --allow-model-code \
    --suite "$suite" --variants "${spec#*:}" > "$OUT/$suite.ndjson"
done
python3 -B joint_report.py --directory "$OUT"
```

Use the stock worker alone to omit the experimental path. No external kernel installation, cache conversion or persistent change is required.
