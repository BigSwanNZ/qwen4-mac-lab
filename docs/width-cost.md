# Can shorter drafts reduce verification time?

**Retain three proposals.** Waiting for the current draft scores changed the estimated median decode rate by **−3.71%** versus the [combined worker](expert-reads.md). When allowed to skip the score check, the rule kept the original path on 854 of 854 starts. Even free scores gave 0.00%. The score rule lost on all eight prompts. Its estimated median changes in the first and second orders separately were −4.98% and −3.70%.

These are local estimates on eight previously seen synthetic tasks. The separate cold retrieval test below measures actual requests after a prefill change. The latest independent fresh screen of the combined worker on the same engine remains +10.33% paired generation and 7.19% less total time after warmup. The objectives remain +25% generation and 15% less complete-answer time in each of two fresh rounds. Results across screens cannot be added.

All measurements used an M3 Ultra with 512 GiB, Qwen4-35B-A3B-oQ6e-mtp, oMLX 0.8.5 and MLX 0.32.5. Each suite ran one temporary worker under the shared lock and resource guard, with two warmups, no prompt caching and one active request. No engine upgrade, quantization, sampling, thinking budget or installed service changes.

## The remaining target

The [first-activation](launch-and-drafts.md) and [warmed](expert-reads.md) screens contain 12 greedy pairs each, including six extended answers. At fixed output and active cycle counts, subtract the same time from every eligible four-row target call in the combined worker. Recompute each generation rate from token count divided by adjusted generation seconds. Solve for the saving where the median paired rate ratio reaches 1.25. Separately divide the excess over 85% of stock wall time on extended answers by their eligible calls. Keep prefill and TTFT fixed.

| Earlier screen | Median gain | Additional ms per eligible call for +25% | Additional seconds for 15% less time on extended answers | Eligible calls on extended answers | Required ms per call for that time saving |
|---|---:|---:|---:|---:|---:|
| First activation included | 10.81% | 1.7192 | 2.4156 | 2,182 | 1.1071 |
| Greedy warmup | 10.33% | 1.7727 | 1.6539 | 1,772 | 0.9334 |

These numbers set a scale for screening the next group of kernels. A constant saving of about 1.8 ms per eligible call would cover both historical gaps. Variable gains and changes in acceptance require new measurements. The screens used different prompts.

## What an earlier decision can save

[Replay](../width_probe.py) · [First order](../evidence/widthcost.ndjson) · [Reversed order](../evidence/widthflip.ndjson) · [Reference](../evidence/combinedtrace.ndjson) · [Recompute](../width_report.py)

The control combines the dynamic Q8 draft vocabulary with the paired hyper-connection kernel. We replayed 854 of 922 actual starts on each pass. Exclusions covered 8 initial windows, 8 final windows, 26 boundary cases, 10 copies, 3 transitions and 13 without a usable preceding fold. These exclusions include facts available only after the call. A practical rule would need advance guards.

Each trial starts from the actual prior hidden rows, tokens, four target score rows, trimmed head cache and backbone cache. The selector uses the same two candidates per group of eight for any nonzero depth. Zero drafts still advance the committed head history. The first target verifies the anchor and the requested number of speculative rows. Only four-row target calls use the paired mixer. Both the acceptance decision and the bonus or correction come from the native target log probabilities.

The second call is a controlled continuation. All arms build the following three proposals using the committed target score rows, repeating the last one to fill four slots. This avoids access to scores a shorter verifier could never see. The live control can use rejected rows too. After rollback, the dependent four-row target and its cache commit run to completion. For every lost position a separate full-width replay commits the identical shorter prefix for comparison. The previous draft, initial verifier, committed cache and next-step comparisons use exact bytes.

Seven arms run in a seeded permutation per start. A second worker reverses every permutation. Medians are taken over starts after averaging the two orders. Decision includes proposal submission and the host read of the greedy result. Chain also includes the next fold, both commits and the second verification. The score wait is **inside** proposal submission. Copying, setup and extra proofs are outside the timers.


| Drafts | Score reads | Decision, ms | Chain, ms | Nested wait, ms | Paired Δ vs three, ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 10.352 | 25.619 | 0.000 | -5.041 |
| 1 | 0 | 11.661 | 27.472 | 0.000 | -3.375 |
| 2 | 0 | 13.338 | 29.228 | 0.000 | -1.455 |
| 3 | 0 | 14.542 | 30.628 | 0.000 | 0.000 |
| 1 | 1 | 12.290 | 28.181 | 1.095 | -2.672 |
| 2 | 2 | 14.549 | 30.308 | 1.976 | -0.268 |
| 3 | 2 | 15.824 | 32.042 | 1.969 | 1.052 |

Of 854 starts, 205, 137, 115, 397 accepted zero, one, two or three proposals respectively. The first selected distribution had rounded maximum log probability zero on 509 starts. Of these, 28 still rejected the first proposal. This score is computed over the draft shortlist. It is an imperfect signal of agreement with the full verifier.

## Fixed-start opportunity

For each task use baseline queued positions Q and generation rate T from the earlier combined trajectory. Each arm adds the paired chain difference plus max(accepted − depth, 0) / T seconds to replace lost positions. Let C be the sum of those changes, counting skipped starts as unchanged. Projected rate gain is (Q / T) / (Q / T + C) − 1. Time saved is −ΣC / Σwall for those tasks. The long answers are Relay, Ledger and Ice. The calculation freezes later opportunities and TTFT. Chains overlap and the real schedule would change, so this is a screening model.

The stopping rule compares the negative maximum log probability, rounded to thousandths of a nat, against separate first and second thresholds. Crossing a threshold stops at that proposal. The grid is −1, 0, 25, 50, 100, 200, 400, 800, 1,600, 3,200 and a sentinel of one billion. Each held-out task uses the thresholds minimizing added seconds over the other seven prompts. The paid variant reads each needed score before launching the next proposal, including two waits if it continues to three. The free variant uses the corresponding arms without waits. The optional rule can stay at three without reading scores if training shows no savings. For a sensitivity check the pooled fit replaces training differences with medians by arm and acceptance count within each training fold, then charges actual held-out times. The policy search is offline. Its results do not establish unseen-task performance.


| Policy | Lost positions | Median decode | Total time saved | Long answers saved |
|---|---:|---:|---:|---:|
| Always 0 | 1558 | -21.32% | -15.19% | -21.32% |
| Always 1 | 909 | -14.07% | -7.65% | -9.95% |
| Always 2 | 397 | -5.43% | -2.88% | -3.70% |
| Paid score rule | 161 | -3.71% | -3.19% | -3.99% |
| Train with pooled prices, pay for scores | 85 | -3.70% | -2.68% | -3.19% |
| Optional score rule | 0 | 0.00% | 0.00% | 0.00% |
| Free score rule | 87 | 0.00% | +1.60% | +2.52% |
| Know accepted count | 0 | +7.88% | +9.39% | +14.00% |
| Best with no lost progress | 0 | +8.47% | +11.66% | +17.54% |
| Best paid arm or skip | 17 | +12.74% | +10.37% | +15.37% |
| Best individual arm without waits | 50 | +15.45% | +13.47% | +20.11% |
| Best using pooled prices | 0 | +4.54% | +8.54% | +13.06% |
| Choose on second, price on first | 99 | +3.53% | +5.76% | +8.40% |
| Choose on first, price on second | 17 | +7.44% | +10.23% | +15.37% |

The last seven rows use future acceptance or measured timings. These choices are unavailable to a running decoder. Picking the minimum observed time at each start also rewards noise. Both passes cleared the admission guard. GPU load prevented an immediate reverse run. 120 and 715 of 5,978 timed chains respectively exceeded 45 ms, a descriptive threshold chosen after seeing the first pass. All were retained. For sensitivity, pool paired differences by arm and accepted count using medians across both orders, or select on one order and charge the other. The raw best-case median of +15.45% fell to +4.54% with pooled prices. With pooled prices, perfect knowledge and the ability to skip both waits, choosing among the three paid arms or the original path yields +2.89%. Requiring the first read on every start lowers that to −0.92%. These are sensitivity checks on the observed sample. They cannot guarantee a gain on a new trajectory.


## Live requests and checks

Cells show TTFT in seconds / tokens per second / wall seconds. Outer timing includes every diagnostic operation. The earlier control is given for scale.

| Task | Starts | Earlier combined | First diagnostic | Reverse diagnostic | Paid rule estimate |
|---|---:|---:|---:|---:|---:|
| lantern | 13 | 0.12 / 221.87 / 0.366 | 0.12 / 10.06 / 5.493 | 0.12 / 9.98 / 5.532 | -6.53% |
| palette | 2 | 0.09 / 162.61 / 0.179 | 0.10 / 13.15 / 1.171 | 0.13 / 8.47 / 1.790 | -1.64% |
| relay | 202 | 0.11 / 181.91 / 3.069 | 0.12 / 7.71 / 69.895 | 0.18 / 6.21 / 86.855 | -3.01% |
| orbits | 14 | 0.11 / 201.70 / 0.370 | 0.11 / 9.20 / 5.659 | 0.16 / 6.02 / 8.642 | -4.42% |
| ledger | 249 | 0.11 / 247.19 / 4.005 | 0.13 / 9.72 / 98.999 | 0.18 / 7.98 / 120.555 | -7.39% |
| ice | 352 | 0.11 / 171.97 / 5.244 | 0.11 / 6.70 / 131.700 | 0.11 / 5.54 / 159.447 | -1.73% |
| tiles | 21 | 0.10 / 246.29 / 0.447 | 0.16 / 7.81 / 11.049 | 0.15 / 8.39 / 10.283 | -20.02% |
| cores | 1 | 5.26 / 250.41 / 5.581 | 5.75 / 41.24 / 7.692 | 5.29 / 53.38 / 6.789 | -2.66% |

Both passes matched the reference messages, terminal reasons, lengths, scores, live trajectories and kernel counts. Each returned 2,665 tokens, including 742 reasoning tokens, with six of eight strict checks passing. Palette and Orbits retained their earlier exact-string misses. The 14,243-token retrieval passed, with only one eligible start. Across both passes, 1,733,620 array comparisons passed, covering 32,452 draft arrays, 20,496 first-target arrays, 532,896 post-commit comparisons and 1,147,776 continuation comparisons. An initial pilot stopped on a live acceptance mismatch. The corrected probe applies the request stop matcher and remaining-token limit before comparing nonterminal windows. Only completed passes are included.

The width study covers greedy paths. It adds no new sampling or blind quality evidence. The [previous screen](expert-reads.md) records the limitations of matched-seed checks.


## Do smaller working sets help cold prefill?

[Replay](../stream_probe.py) · [Measurements](../evidence/streamcost.ndjson) · [Analysis](../stream_report.py) · [Previous projection measurements](bulk-and-depth.md)

We kept the 4,096-token outer schedule and split the work **inside** a selected layer. The 11,487 and 35,598 token retrieval tasks exercise the first, middle and last chunks at layers 2 and 37. Both stages have eight full sites and two sites for each tail length.

- In the Q6 expert block, route and sort once globally. Split the sorted map into consecutive groups of 8 × tile size, gather the original rows, then run native gate/up, gated activation and down in each group. Concatenate in sorted order before the original weighted reduction and shared branch. This caps the size of each full input expansion at 64, 32 or 16 MiB versus 128 MiB. Peak memory was not measured.
- In the gated delta network (GDN), call the native fused block on adjacent time slices, carrying the convolution and recurrent states forward on a private cache. Rejoin the outputs along time. The four Q8 inputs are independently recomputed on slices and compared with the unsplit projections. Also compare actual outputs and both terminal states.
- Lazy builds one graph. Submit adds asynchronous evaluation after each tile. Both modes synchronize at the end. Each timed call includes splitting and reassembly. One warmup per arm precedes four shuffled orders and their reversals per site. Times are medians of site medians, deltas use matched repetitions. Wins count sites faster than native.

528 of 792 candidate tensor comparisons and all 168 native checks passed across 24 captures. The 1,344 timed calls exclude the proofs. Expert checks cover both projections, the intermediate activation and full block output. None of the replay results entered the live cache or the answer.

| Block | Arm | 4,096 ms | Δ 4,096 | Δ 3,294 | Δ 2,829 | Wins at 4,096 | Exact sites |
|---|---|---:|---:|---:|---:|---:|---:|
| Experts | Native | 13.915 | +0.000 | +0.000 | +0.000 | — | 12/12 |
| Experts | Lazy 2048 | 14.971 | +0.896 | +0.713 | +0.926 | 0/8 | 12/12 |
| Experts | Submit 2048 | 14.817 | +0.884 | +0.666 | +0.892 | 0/8 | 12/12 |
| Experts | Lazy 1024 | 15.326 | +1.277 | +1.107 | +1.016 | 0/8 | 12/12 |
| Experts | Submit 1024 | 15.156 | +1.145 | +1.010 | +1.257 | 0/8 | 12/12 |
| Experts | Lazy 512 | 16.016 | +2.071 | +1.484 | +2.165 | 0/8 | 12/12 |
| Experts | Submit 512 | 15.812 | +1.865 | +1.337 | +1.777 | 0/8 | 12/12 |
| GDN | Native | 15.628 | +0.000 | +0.000 | +0.000 | — | 12/12 |
| GDN | Lazy 2048 | 15.444 | -0.450 | -0.383 | +0.024 | 6/8 | 0/12 |
| GDN | Submit 2048 | 15.944 | +0.107 | -0.172 | +0.285 | 4/8 | 0/12 |
| GDN | Lazy 1024 | 17.743 | +1.739 | +2.005 | +0.477 | 0/8 | 0/12 |
| GDN | Submit 1024 | 16.515 | +0.493 | +0.518 | +0.648 | 0/8 | 0/12 |
| GDN | Lazy 512 | 17.132 | +0.860 | +1.073 | +0.936 | 0/8 | 0/12 |
| GDN | Submit 512 | 17.730 | +1.509 | +1.205 | +1.964 | 0/8 | 0/12 |

Every expert tile passed every bit check and lost time at all eight full sites. The smallest median penalty was 0.884 ms. Retain the native global gather. The apparent 0.450 ms GDN saving at 2,048 rows fails the numerical gate. Across all 72 GDN site and arm combinations the QKV and Z projections and the convolution state agreed. Both B and A differed in every case. The recurrent state and the output changed in 60 of the 72 comparisons.

### Keep the gate projections at their native length

[Full controls](../evidence/gatecost.ndjson) · [GDN implementation](../stream_probe.py)

We changed one detail in a separate worker. Compute the two small controls once on the entire input and slice their results in order. Run the other projections, convolution, recurrence and output on consecutive tiles as before. The timer includes computing both controls on every call. All 504 comparisons of projections, outputs and terminal states now passed, as did 96 native checks. This isolates a way to preserve observed values without changing the weights. The sweep below adds 672 timed calls.

| GDN arm | 4,096 ms | Paired Δ 4,096 | Δ 3,294 | Δ 2,829 | Wins at 4,096 |
|---|---:|---:|---:|---:|---:|
| Native | 15.264 | 0 | 0 | 0 | — |
| Lazy 2,048 | 14.470 | −0.770 | −0.418 | +0.039 | 8/8 |
| Submit 2,048 | 15.037 | −0.015 | −0.152 | +0.162 | 4/8 |
| Lazy 1,024 | 15.851 | +0.639 | −0.318 | −0.108 | 0/8 |
| Submit 1,024 | 15.278 | +0.147 | +0.143 | +0.297 | 2/8 |
| Lazy 512 | 14.960 | −0.115 | +0.029 | −0.069 | 4/8 |
| Submit 512 | 15.803 | +0.817 | +0.090 | +0.724 | 0/8 |

Only lazy 2,048 on full steps won at all eight full sites. Its 0.770 ms saving would amount to about 22 ms per full step at 29 eligible layers, assuming the same improvement in the complete graph. We kept both tail lengths on the stock path for the next trial.

### Diagnostic overhead

| Input tokens | Earlier diagnostic | With tiled replays | With intact gates |
|---:|---:|---:|---:|
| 11487 | 4.22 / 226.14 / 4.593 | 17.45 / 222.62 / 17.822 | 11.09 / 226.38 / 11.459 |
| 35598 | 13.40 / 194.22 / 13.821 | 28.07 / 135.96 / 28.662 | 19.49 / 200.43 / 19.900 |

Both retrieval responses matched the earlier [cold diagnostic](joint-cost.md) including the requested lines, stop, lengths, cycles and message hashes. The columns use the same TTFT / tok/s / wall convention. The extra synchronous work occurs before the first token. These times cannot be used as a live latency comparison.

## Timed retrieval with intact control gates

[Implementation](../gate_path.py) · [Results](../evidence/gatepair.ndjson)

A new stock-depth worker first ran both prompts in proof mode. Starting at the same live input and state, it compared tiled output, convolution state and recurrent state with native tensors on every eligible layer of every full step. All 870 comparisons passed. Each step had 29 eligible GDN calls. The worker retained the native path for the other layers, partial steps, head, verification and all generation. The timing phase used separate uncached requests in the same worker. Stock and tile alternated first place across repetitions. Both pass through the instrumentation. Each tiled layer advances the original cache once after the two halves.

TTFT / generation rate / wall time use seconds, tokens per second and seconds. Savings use unrounded wall times.

| Input | Order | Stock | Tiled | Wall saved |
|---|---|---:|---:|---:|
| 11,487 | Stock first | 4.21 / 235.47 / 4.5624 | 4.17 / 236.93 / 4.5251 | 0.82% |
| 35,598 | Stock first | 13.99 / 203.35 / 14.3930 | 13.27 / 202.34 / 13.6754 | 4.99% |
| 35,598 | Tiled first | 13.40 / 202.27 / 13.8034 | 13.26 / 200.27 / 13.6722 | 0.95% |
| 11,487 | Tiled first | 4.21 / 235.79 / 4.5648 | 4.17 / 236.04 / 4.5285 | 0.80% |

Across four pairs the tile ran on 580 eligible layer calls. TTFT summed to 35.81 → 34.87 seconds. Total time fell from 37.3236 to 36.4012 seconds (2.47%). The paired median wall saving was only **0.88%**. The first long pair accounted for 0.718 of the 0.922 seconds saved, and the stock TTFT on the repeat fell by 0.59 seconds. With two prompts, two orders and variable load, the larger saving is uncertain. Paired median generation changed by −0.20%. The proof and all eight timed responses matched the historical message hashes, lengths, verification cycle counts and required retrieval lines.

Keep this as a prefill candidate for wider testing alongside a stronger decode candidate. This is a narrow greedy retrieval experiment. Check different lengths, sampling and multiple fresh tasks before any installation. The patch exists only in the isolated worker.

## Reproduction

Run `python3 -B width_report.py`, `python3 -B stream_report.py` and `python3 -B -m unittest discover -s tests -v` offline. The reports use the published references and check order, scores, proof counts and trajectories. Matching recorded counts does not repeat the device-side comparisons.

Hardware trials require the [trusted installation](../README.md), the shared state directory and a new private output directory. Each command starts an isolated worker and checks resources before admission. Exit 75 means the trial was deferred. Closing the worker removes the experimental path.

```sh
set -e
: "${STATE:?Set the shared state directory}"
: "${OUT:?Set a private output directory}"
mkdir -p "$OUT"
for spec in widthcost:5 widthflip:6 streamcost:7 gatecost:8 gatepair:9
do
  suite=${spec%:*}
  python3 -B guarded_run.py --state-dir "$STATE" -- --allow-model-code \
    --suite "$suite" --variants "${spec#*:}" > "$OUT/$suite.ndjson"
done
python3 -B width_report.py --directory "$OUT"
python3 -B stream_report.py --directory "$OUT"
```
