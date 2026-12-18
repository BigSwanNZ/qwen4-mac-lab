# GPU-selected draft vocabulary and device launch costs

**The combined worker improved median paired generation by 10.81% on six fresh tasks run twice.** The 12 answers took 48.623 → 45.643 seconds in total, a 6.13% reduction. Code and prose took 8.50% less time. Six previously seen natural completions took 10.15% less time in a separate worker pair. Initial use hurt short requests and cold retrieval barely changed. All 51 greedy pairs and 12 matched-seed pairs agreed on normalized returned messages. Sampling bypassed both kernels. Keep the installed service unchanged. The 25% generation and 15% completion targets remain open.

Single M3 Ultra, local Qwen4-35B-A3B-oQ6e-mtp, oMLX 0.8.5, MLX 0.32.5, fixed MTP depth three. All suites used a shared lock and resource checks, temporary workers, one active request, no prefix cache and two warmups on the stock path per worker. We held the checkpoint, quantization, prompt, thinking budget, target decision rules and sampler fixed. There was no engine upgrade. These are lab-only changes.

## What saved time

[New tasks and order](../bucket_cases.py) · [Four workers](../evidence/bucketlive.ndjson) · [Metal selector and scorer](../bucket_head.py) · [Paired mixer](../hc_path.py)

For each greedy request we rotated the four workers, then reversed that order on a second pass over the same tasks. This is one screen. The first real activation is included. TTFT and tok/s are medians within an arm. Rate change is the median of candidate / stock − 1 within pairs. Wall time sums local non-streaming HTTP requests through response decoding. Savings use the ratio of sums. The ratio of the two displayed rate medians measures something different.

| Arm | TTFT, s | tok/s | Paired rate | Faster | Wall, s | Saved | Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| a · installed | 0.110 | 193.685 | — | — | 48.6228 | — | 2,352 |
| Z · [paired Q8 mixer](dispatch.md) | 0.110 | 198.655 | +2.71% | 11/12 | 47.6028 | 2.10% | 2,352 |
| X · dynamic draft head | 0.110 | 210.365 | +7.92% | 11/12 | 45.9554 | 5.49% | 2,366 |
| O · both | 0.110 | 208.820 | +10.81% | 11/12 | 45.6425 | 6.13% | 2,366 |

| Stock → O | TTFT, s | tok/s | Paired rate | Wall, s | Saved |
|---|---|---|---:|---|---:|
| Bridge posts | 0.100 → 0.100 | 181.90 → 145.67 | −19.80% | 0.828 → 1.124 | −35.71% |
| Tunnel length problem, thinking | 0.110 → 0.110 | 208.10 → 236.48 | +13.65% | 0.780 → 0.709 | 9.06% |
| Sliding minimum in Python | 0.130 → 0.130 | 205.13 → 220.95 | +7.72% | 14.002 → 13.029 | 6.94% |
| Lunar eclipse, thinking | 0.110 → 0.110 | 166.64 → 182.89 | +9.75% | 16.350 → 14.918 | 8.76% |
| Delivery notices | 0.110 → 0.115 | 145.21 → 164.27 | +13.13% | 6.823 → 6.067 | 11.08% |
| 12,361-token meter log | 4.605 → 4.595 | 246.74 → 259.42 | +5.16% | 9.840 → 9.795 | 0.46% |

* The first and reversed pass gave +6.66% and +11.93% paired rates. O lost to X on first-pass wall time, 23.262 vs 22.987 s. The first bridge request took 0.412 → 0.745 s at 182.59 → 87.47 tok/s. The repeat took 0.416 → 0.379 s. First use includes setup, whose separate cost was not measured. Both short tasks together took **14.00% longer**. All six longer code and prose pairs were faster, totaling 37.174 → 34.014 s.
* X and O both activated in 2,224 windows, with 6,672 draft projections per worker. O also replaced 81 down and 81 up calls in each of 2,264 target windows. Eligibility differs between incoming target and outgoing draft work. The full target still checks every proposed token. The 14 additional verification cycles reflect a real cost to changing proposals.
* Every arm returned 6,842 tokens, including 2,222 reasoning tokens, and passed 6/12 strict checks. We compared SHA-256 of the sorted full message after dropping generated tool call IDs, completion and reasoning lengths, stop reasons, input lengths and scores. Identical hashes cannot establish general correctness.
* Local inspection after timing found the correct numbers 82 and 735 with extra formatting or text. The Python reply included prose and code fences, failing the source-only check. Static inspection found a value/index deque and the requested size-two eviction test with pushes 1, 2, 3 and expected minimum 2. No generated code was executed. Both prose items passed length and keyword checks. The eclipse explanation covered alignment and visibility. The notices example used SMS instead of the requested email context. Both retrieval passes reproduced the three lines exactly. This review was limited and unblinded.

### Previously seen tasks and sampling

[Known tasks](../cases.py) · [Second worker pair](../evidence/bucketcheck.ndjson)

The known suites ran consecutively in two newly loaded workers with alternating order. They provide regression checks. Only the final row below uses the four-worker screen, with matched seeds after greedy activation.

| Stock → O | Pairs | Median TTFT, s | Median tok/s | Paired rate | Wall, s | Saved | Strict scores |
|---|---:|---|---|---:|---|---:|---|
| Short, including six tool calls | 30 | 0.110 → 0.110 | 156.66 → 167.52 | +7.65% | 10.736 → 10.622 | 1.07% | 23/30 both |
| Natural completions with thinking | 6 | 0.110 → 0.105 | 195.95 → 214.31 | +11.67% | 21.001 → 18.869 | 10.15% | Unscored |
| Cold document retrieval | 3 | 8.280 → 8.280 | 200.99 → 207.19 | +2.09% | 26.732 → 26.710 | 0.08% | 3/3 both |
| Sampled arithmetic | 12 | 0.080 → 0.080 | 134.49 → 135.04 | −0.17% | 2.125 → 2.135 | −0.50% | 6/12 both |

* On the short set, 26/30 rates improved. Eight took longer end to end, including the first request at 0.207 → 0.319 s. Both sides failed the same four balance and three filtering checks. All six complete replies finished sooner with identical messages and 3,904 tokens including 2,506 reasoning tokens per side. Spot checks found the 257/275 discrepancy and quarantine uncertainty intact, correct 109.44 m² and four additional boards, and the correct eight-day critical path. The area reply exceeded the three-line format. No blind quality score is assigned.
* At 10,596 / 22,206 / 35,598 input tokens the total seconds changed by −0.017 / +0.004 / −0.009. TTFT on the longest remained 13.41 s out of 13.82 → 13.81 s. Speeding decode alone hardly changes this wait.
* Temperature 1, top-p 0.95, top-k 20, six seeds on each of two prompts. All 54 sampled cycles per arm bypassed both optimizations. All four workers agreed, with 191 tokens per arm. Every English answer gave 323 with extra calculation and every Chinese answer returned 403 exactly. This checks bypass on matched streams. Independent draws, broader sampling and blind review remain open.

## Why change the vocabulary calculation?

[Device controls](../launch_probe.py) · [Dependent replay](../joint_probe.py) · [Raw timings and receipts](../evidence/launch.ndjson)

The next RMS reduction was already part of the residual and down kernel. At all 30 recurrent layers the mixer output passed directly into a stacked 2,048 → 12,352 projection for qkv, z, b and a. Proofs compared this handoff bitwise. The two originally proposed fusion boundaries therefore offered no separate operations to remove on the tested decode path.

We cloned live states at cycles 0, 67 and 173 where present, 14 sites across eight development prompts. The first four-row verification on each copy committed a controlled one-draft prefix. Genuine MTP proposals were submitted before rollback. The next target consumed them and committed fully. Each of three shuffled blocks and its reversal included the native and hook-only paths plus five controls over eight groups, 42 arms in total. Timing includes both targets, draft work and rollback. Setup, state copies and proofs stay outside timing. The second target always uses the original kernels. No precomputed value reaches a live answer.

* **Ready** gates exact saved outputs on the live inputs. **Edge** adds a dependent tag without a Metal marker kernel. **Stamp** runs a one-thread kernel per boundary, mixing a tag with a bit from live input. Saved outputs depend on its receipt. **Copy** also copies the saved outputs in that kernel. **Extra** keeps the real operation and copies its actual outputs. All receipts are explicit evaluation outputs and their identities are checked after timing. Unused padding is excluded from value checks.
* Native median first decision was 12.402 ms and the two-target chain took 28.381 ms. Hook-only paired change was +0.017 ms. Each cell below is a median of within-site paired time differences against native in ms. Negative saves time. The effects include graph dependencies, dispatch and overlap. Neither launch counts from hardware counters nor physical DRAM traffic were measured.

| Boundaries | Count | Ready | Edge | Stamp | Copy | Extra |
|---|---:|---:|---:|---:|---:|---:|
| Residual, normalization, down | 81 | −3.039 | −3.055 | −0.958 | −0.644 | +0.495 |
| Up and mix | 81 | −1.471 | −1.449 | −0.917 | −0.678 | +0.369 |
| GDN input | 30 | −1.480 | −1.505 | −1.248 | −1.181 | +0.177 |
| GDN output | 30 | −0.892 | −0.909 | −0.508 | −0.470 | +0.121 |
| Both mixer stages | 162 | −3.666 | −3.724 | −1.994 | −1.352 | +0.843 |
| Both GDN stages | 60 | −2.090 | −1.929 | −1.882 | −1.527 | +0.219 |
| Draft vocabulary | 3 | −1.740 | −1.761 | −1.730 | −1.716 | +0.012 |
| All | 225 | −6.897 | −6.578 | −5.345 | −4.496 | +1.095 |

Paired directly across all boundaries, stamp cost 1.392 ms over edge, copying added 0.799 ms over stamp, and extra cost 1.097 ms over hooks. The per-group values do not add. Among individual stages, draft vocabulary retained the largest saving in the copy control. Three calls offered 1.716 ms of headroom even after copying 1.49 MB of results. The [original stock budget](branch-budget.md) was about 3.364 ms per ordinary window.

Across 3,528 timed chains we also ran separate equivalence trials with 127,008 state and proposal array comparisons, 212,310 local checks, and 197,568 device and 65,856 dependency-only receipts including proofs. All three diagnostic suites agreed with historical request and trajectory hashes over 913 cycles, 2,665 tokens and 742 reasoning tokens per suite. Each scored 6/8. Outer diagnostic timings include the probes.

## From prior scores to three cheaper proposals

[Coverage probe](../band_probe.py) · [Coverage matrices](../evidence/bands.ndjson) · [Score proof](../evidence/bucketproof.ndjson)

1. For each token take its largest log probability over the four immediately preceding target rows. Group vocabulary IDs by remainder modulo 31,040. Keep the best two IDs in each group of eight, preferring smaller IDs on ties. Share that selection across the next three greedy draft calls. This GPU selection needs no future tokens, prompt-specific tables or CPU readback.
2. At 877 eligible incoming windows, 1,623 stock draft tokens were accepted. The coverage probe excluded 11 copy windows, 12 without prior scores and 13 boundary cases. Truncating an accepted prefix at the first missing proposal would lose 194 tokens with the older compact list, 47 with the wide list, 43 with 16×2, 25 with 8×2, 23 with 16×4 and 5 with 8×4. The chosen 8×2 retained all three proposals at 842 starts. These are fixed-start estimates. Changed drafts can shift later verification boundaries.
3. A second Metal kernel computes the selected 62,080 affine Q8 rows with the installed dot order. It fills the other 186,240 logits with negative infinity. Nominal packed weights and metadata shrink from 540.34 to 135.09 MB per projection, about 1.216 GB less per eligible window before cache effects. No weight or scale changes. Only singleton plain greedy drafts qualify. Sampling, copy paths, nearby alignment boundaries and live processors bypass the shortlist.
4. On **884 outgoing** eligible windows, the shadow worker validated selection by a separate sort, compared 164,636,160 selected BF16 logits byte for byte and checked the mask, then returned the original outputs. The outgoing count uses eligibility at proposal time, unlike the incoming coverage study. Top choices agreed in **2,617/2,652** calls at identical inputs. The other 35 changed. This is an approximate proposer with unchanged full target decisions. Output equality on a finite screen cannot prove universal parity.

## Remaining work and reproduction

For the six new code and prose pairs, reaching 15% less wall time would require another 2.416 s, or 1.125 ms per active draft window at fixed activity. For each pair estimate the generation gap by subtracting tokens / (1.25 × stock rate) from tokens / candidate rate and dividing by candidate active windows. The median is 1.754 ms. Corresponding estimates on known complete replies are 0.848 and 1.611 ms. These are planning estimates with existing counts. New schedules require new measurements. See [next experiments](../ROADMAP.md).

Run `python3 -B launch_report.py` and `python3 -B -m unittest discover -s tests -v` offline. The report validates known case identities, metadata, counters and paired outcomes and fails on disagreement. Keep divergent raw trials for diagnosis. The public files contain synthetic labels, hashes, timings, scores and counters. Generated responses were inspected using a temporary post-timing recorder and are omitted.

For new trials use the [trusted installation](../README.md), the existing shared lock directory and a new private output directory. The four-arm screen needs enough memory for four simultaneous workers. Run serially on an idle host.

```sh
set -e
: "${STATE:?Set the shared experiment state directory}"
: "${OUT:?Set a private results directory}"
mkdir -p "$OUT"
for spec in launch:N bands:Q bucketproof:G bucketlive:aZXO bucketcheck:aO
do
  suite=${spec%:*}
  python3 -B guarded_run.py --state-dir "$STATE" -- --allow-model-code \
    --suite "$suite" --variants "${spec#*:}" > "$OUT/$suite.ndjson"
done
python3 -B launch_report.py --directory "$OUT"
```

All patches belong to isolated workers. Exiting them restores the plain execution path. No daily installation change is needed.
