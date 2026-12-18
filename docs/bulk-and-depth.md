# Cold projections and the cost of a deeper draft

**Keep the stock depth of three.** Two independent worker launches priced the same 402 opportunities to extend a draft from three to six tokens. On the recorded starts, doing this after one full acceptance would reduce the estimated median rate by 7.04%. Even picking individual starts with perfect hindsight only gives an estimated 5.10% gain. No task reaches 25% under that cost model.

A separate prefill experiment found that most of the time in the two largest stages goes to matrix products. The new Metal recurrence matched the tested values but gave no consistent time saving. The other shortcuts changed intermediate values. None advanced to live generation.

One M3 Ultra, macOS 26.5.2, Qwen4-35B-A3B-oQ6e-mtp, oMLX 0.8.5 and MLX 0.32.5. The guard and shared experiment lock admitted three serial hardware suites. Each started a disposable instance with two warmups and no prompt caching. All live requests used the original verifier, precision, 4,096-token prompt step, fixed depth three and original thinking settings. No engine upgrade. This study uses greedy development prompts. It supplies no sampled comparison, new holdout round or user-facing speed claim.

## Can three extra proposals pay for a wider verification?

[Detached replay](../depth_probe.py) · [First order](../evidence/depthcost.ndjson) · [Reverse order](../evidence/depthflip.ndjson) · [Earlier controls](../evidence/rankbase.ndjson)

The eight synthetic requests produced the same 913 live cycles in each run. A trigger requires the immediately preceding ordinary window to accept all three drafts and queue four tokens. Of 423 such starts, five used the existing context copier and 16 failed the fold or boundary guard. The probe requires a four-token committed head fold and excludes starts within 11 tokens of a commit boundary. The candidate never supplies tokens to the request.

At each eligible start the diagnostic copies the target history and the head cache from just before the prior fold. Each arm regenerates its own proposals, verifies every position with the target, takes the actual greedy prefix and correction or bonus, applies the request stop matcher and commits the target cache. It also folds the result through the head, generates three new drafts, runs a dependent four-row verification and rolls back to the next accepted prefix. This last step deliberately prices a continuation even at a stop. Only the first decision contributes progress. This is a local cost comparison with a controlled continuation, not a simulated response.

An independent reference splits seven target inputs into two ordinary four-row forwards. The final padding position is ignored. For shorter commits the reference rebuilds just the first four rows before rolling back. Each site compares the two three-token proposal vectors and their distributions to the live state, the first four logits and hidden rows across widths, then all seven logits and hidden rows and 112 continuation arrays against the split calculation. These include target and head caches, dependent predictions and draft distributions. The test covered **99,696 bitwise comparisons** over two runs. Every counted extra position also agreed with the subsequent live token stream. Retained records contain lengths, counts, hashes and times.

The first worker alternates which depth goes first within a task. The second worker reverses every pair. Elapsed nanoseconds cover proposal submission, remaining time through greedy verification, submission of the next drafts with rollback, and the remaining work through dependent cache evaluation. Copies and proofs are outside timing. Host submission overlaps device work. Pair differences use the sum of all four spans. Both timings for each site are averaged before computing the combined estimates. The two runs include 1,608 timed chains.

| Minimum prior full accepts | Starts | Added 0 / 1 / 2 / 3 positions | Median extra ms | Free proposals and rows | Charge every trigger | Best subset in hindsight |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 402 | 186 / 30 / 32 / 154 | 9.922 | +23.69% | −7.04% | +5.10% |
| 2 | 259 | 108 / 21 / 15 / 115 | 9.889 | +6.91% | −4.61% | +2.68% |
| 3 | 181 | 65 / 19 / 11 / 86 | 9.911 | +2.86% | −2.72% | +1.23% |

For the first trigger, time from the start of drafting through the first decision rose from 16.326 to 25.987 ms. Including continuation, medians were 33.254 and 43.161 ms. The first order alone yielded −6.77% at all triggers and +4.99% with hindsight. The reversed order yielded −7.55% and +5.86%. Timing varied noticeably on the shared host. The first run included a 72.93 ms control chain on the ledger task and a 154.55 ms deep chain on the tile task. All timings were retained. The hindsight calculation can exploit noise, including three negative average costs.

| Task | Baseline queued | Starts | Extra positions | All triggers | Hindsight |
|---|---:|---:|---:|---:|---:|
| Lanterns | 53 | 12 | 21 | −7.47% | +6.09% |
| Palette | 13 | 3 | 4 | −4.63% | +8.96% |
| Relay | 537 | 67 | 53 | −8.98% | +3.35% |
| Orbits | 50 | 9 | 10 | −9.01% | +6.90% |
| Ledger | 960 | 189 | 356 | −4.16% | +7.55% |
| Ice | 881 | 103 | 86 | −6.61% | +4.09% |
| Tiles | 84 | 17 | 23 | −19.33% | +4.12% |
| Cores | 79 | 2 | 3 | −5.59% | 0.00% |

For each task, let Q be its baseline queued positions and T its earlier uninstrumented decode rate. A selected set of starts adds E positions and C paired seconds. The estimated rate factor is (Q + E) / (Q + T C). To check a desired factor f, take every start whose gain minus f times its cost in baseline tokens is positive. The sum of those positive terms must reach (f − 1) Q. The [report](../bulk_report.py) searches this criterion and the tests cross-check it against exhaustive enumeration. Percentages are medians across tasks. Even the unpriced 556 additional positions can overlap. A different schedule would move future starts. These estimates apply only to the observed starts and cost assumptions.

### Ordinary requests and diagnostic overhead

Each cell gives seconds to first token / generated tokens per second / wall seconds. The control was measured in the earlier [branch study](branch-budget.md). Diagnostic elapsed time includes copies, all comparison arms and the independent split proof. The first pilot failed the terminal stream comparison on the palette task. The corrected diagnostic applies a copy of the live stop matcher and the remaining token limit before folding the next head.

| Task | Earlier stock | First diagnostic | Reverse diagnostic |
|---|---|---|---|
| Lanterns | 0.12 / 207.01 / 0.384 | 0.12 / 29.55 / 1.950 | 0.12 / 29.47 / 1.955 |
| Palette | 0.09 / 158.40 / 0.182 | 0.09 / 28.94 / 0.582 | 0.10 / 28.63 / 0.587 |
| Relay | 0.11 / 160.23 / 3.470 | 0.11 / 43.10 / 12.599 | 0.11 / 35.85 / 15.124 |
| Orbits | 0.11 / 183.16 / 0.396 | 0.12 / 34.26 / 1.613 | 0.12 / 34.21 / 1.614 |
| Ledger | 0.12 / 225.16 / 4.387 | 0.12 / 32.60 / 29.606 | 0.12 / 32.43 / 29.758 |
| Ice | 0.11 / 150.81 / 5.964 | 0.12 / 44.13 / 20.111 | 0.12 / 37.67 / 23.538 |
| Tiles | 0.10 / 220.34 / 0.485 | 0.10 / 23.49 / 3.721 | 0.10 / 31.54 / 2.800 |
| Cores | 5.26 / 245.31 / 5.589 | 5.87 / 80.15 / 6.877 | 5.90 / 71.22 / 7.023 |

All eight requests matched the earlier message and trajectory hashes, stopping reasons, lengths and scores on both passes. Each pass produced 2,665 tokens including 742 reasoning tokens. The same six of eight strict checks passed. Palette and orbits still miss the exact-string check. The retrieval matched three complete records. Code checks only inspect syntax and structure. These observations validate the diagnostic controls, without establishing general answer quality.

## Which prefill operations matter?

[Probe](../bulk_probe.py) · [Metal and projection experiments](../bulk_metal.py) · [Measurements](../evidence/bulk.ndjson) · [Cold controls](joint-cost.md)

At 11,487 and 35,598 prompt tokens, capture target layers 2 and 37 (zero based) in the first, middle and final chunks. An initial guard rejected layer 1, whose PLE cache has four entries instead of two. The experiment covers the ordinary fused path. Each stage uses real activations. The probe reconstructs the weighted expert branch with the runtime's routing order and the GDN with its actual prework inputs and initial recurrent state. All 216 control comparisons passed, including router choices and scores, weighted outputs, projections and both GDN states.

Each stage has eight layer sites at 4,096 rows, plus two sites each at 3,294 and 2,829 rows. Four shuffled orders and their reversals give 2,400 timed calls across 24 sites. The tables show medians of within-site medians in milliseconds. Timings for individual stages include separate evaluation barriers and cannot be summed to predict a full call. Whole-stage calls retain the device dependencies.

| Expert operation | 4,096 | 3,294 | 2,829 |
|---|---:|---:|---:|
| Router and top eight | 0.630 | 0.520 | 0.498 |
| Sort and inverse map | 0.356 | 0.358 | 0.370 |
| Expand token rows | 0.456 | 0.415 | 0.361 |
| Q6 gate and up | 7.323 | 6.063 | 5.288 |
| Gated activation | 0.388 | 0.365 | 0.341 |
| Q6 down | 3.992 | 3.336 | 2.924 |
| Weighted reduction | 0.484 | 0.433 | 0.410 |
| Shared branch | 1.522 | 1.312 | 1.160 |
| Full stock block | 13.244 | 10.827 | 9.476 |
| Reconstructed block | 13.277 | 10.831 | 9.465 |
| Expansion with gate and up | 7.516 | 6.241 | 5.412 |
| Direct row indices with gate and up | 40.548 | 32.668 | 28.101 |

Each 4,096-row expansion produces 128 MiB of routed inputs. Passing both token and expert maps directly into MLX gather avoids constructing this array. The token map is unsorted. This path was much slower and failed the gate and up bit check at all 12 sites. Across lengths, 148 to 208 of 256 experts were active per sampled layer. Packing and projection work warrant investigation together.

| Gated delta operation | 4,096 | 3,294 | 2,829 |
|---|---:|---:|---:|
| Combined native input projections | 9.072 | 7.372 | 6.399 |
| QKV alone | 6.060 | 4.953 | 4.301 |
| Z alone | 3.188 | 2.626 | 2.294 |
| A and B gates alone | 0.362 | 0.328 | 0.325 |
| Fused convolution and normalization | 0.699 | 0.580 | 0.514 |
| Recurrence with gate preparation | 2.340 | 1.955 | 1.708 |
| Output normalization and gating | 0.443 | 0.395 | 0.376 |
| Output projection | 3.202 | 2.660 | 2.330 |
| New recurrence without shared staging | 2.945 | 2.426 | 2.116 |
| Native full call | 15.106 | 12.222 | 10.312 |
| New full call | 15.104 | 12.228 | 10.705 |
| Stacked Q8 inputs | 9.265 | 7.510 | 6.479 |
| Stacked materialized inputs | 9.109 | 7.443 | 6.476 |

The Metal kernel retains the eight-lane reduction order and reads Q, K and V directly without threadgroup staging. All 60 comparisons of readout, recurrent state, final projection and cache values matched. At 4,096 rows the isolated recurrence added 0.621 ms. The full call saved a paired median of just 0.023 ms, with five of eight sites faster. At 2,829 rows the full call added 0.377 ms. Retire this path.

Combining four input projections into one matrix changed **both small control projections** at every site, while QKV and Z matched. The same pattern appeared with a temporary BF16 materialization of the original Q8 values. The test excludes the one-time packing and materialization cost and includes the contiguous copies required by the following kernels. Neither alternative passed. No converted weight or candidate activation was used by the live requests.

Both retrieval messages and all six requested lines matched the cold controls. The plain and instrumented measurements were 4.22 / 226.14 / 4.593 versus 13.53 / 227.37 / 13.895 for the shorter document, then 13.40 / 194.22 / 13.821 versus 22.35 / 197.28 / 22.760 for the longer one. Each triple uses the same units as the request table. These two passes measure diagnostic overhead. No accelerated inference result follows.

## Reproduction

From a clean checkout, run `python3 -B bulk_report.py` and `python3 -B -m unittest discover -s tests -v`. The report uses the published cold and trajectory controls. The raw stage intervals are nanoseconds in the [seeded order](../bulk_probe.py). Proof flags in the GDN candidate column cover two recurrent values, three full-call values, then QKV, Z, B and A for each projection test. Each depth timing stores depth three followed by depth six. The `first` field of each trial identifies execution order.

For local measurement follow the [trusted runtime instructions](../README.md). Use a common lock directory for all trials and a fresh private results directory. Keep the hardware jobs serial. The guard exits on a busy machine.

```sh
set -e
: "${STATE:?Set the shared experiment state directory}"
: "${OUT:?Set a new private results directory}"
mkdir -p "$OUT"
for spec in bulk:K depthcost:E depthflip:F
do
  suite=${spec%:*}
  python3 -B guarded_run.py --state-dir "$STATE" -- --allow-model-code \
    --suite "$suite" --variants "${spec#*:}" > "$OUT/$suite.ndjson"
done
python3 -B bulk_report.py --directory "$OUT"
```

All candidate operations are confined to the three diagnostic worker types. Running the ordinary installed engine requires no changes. Model weights, response text, cache tensors and token IDs are excluded from the published measurements.
