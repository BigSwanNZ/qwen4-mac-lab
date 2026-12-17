# Can a second draft recover enough work?

**Keep fixed depth 3.** Only 87 of 902 alternative continuations advanced past the original window. On these same starting positions, even free alternatives raised the median local progress per task by only 1.09%. The experiment then moved to the target model. Replaying exact precomputed outputs of all 40 gate/up stages saved 2.57 ms per target call, short of the estimated 3.36 ms per ordinary window required for 25% higher throughput. Precomputing an entire feed-forward block at every layer saved 4.47 ms. These diagnostics depend on prior knowledge of the answer or activations. Neither can serve new requests.

One M3 Ultra, local Qwen4-35B-A3B-oQ6e-mtp, MLX 0.32.5 and oMLX 0.8.5. All four suites used the same weights, quantization, greedy target, reasoning policy for each task and depth 3. Each ran serially in a separate temporary worker with prompt caching disabled, after the usual two warmups. There was no engine upgrade or change to the running service.

## Eight natural completions

[Tasks and checks](../branch_cases.py) · [Plain worker](../evidence/rankbase.ndjson) · [Trajectory control](../evidence/ranktrace.ndjson) · [Shadow branches](../evidence/rank.ndjson) · [MoE replays](../evidence/moebudget.ndjson)

Time and speed in this table come from the plain worker. Extra tokens count **local** progress at the original starts.

| Task | Input | Output | Reasoning | First token, s | Tokens/s | Total, s | Cycles | Extra | Strict check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| lantern | 86 | 54 | 52 | 0.12 | 207.01 | 0.384 | 15 | 0 | pass |
| palette | 60 | 14 | 0 | 0.09 | 158.40 | 0.182 | 4 | 0 | fail |
| relay | 75 | 538 | 0 | 0.11 | 160.23 | 3.470 | 210 | 57 | pass |
| orbits | 78 | 51 | 44 | 0.11 | 183.16 | 0.395 | 16 | 0 | fail |
| ledger | 83 | 961 | 0 | 0.12 | 225.16 | 4.387 | 265 | 21 | pass |
| ice | 74 | 882 | 565 | 0.11 | 150.81 | 5.964 | 367 | 88 | pass |
| tiles | 63 | 85 | 81 | 0.10 | 220.34 | 0.485 | 23 | 3 | pass |
| cores | 14,243 | 80 | 0 | 5.26 | 245.31 | 5.589 | 13 | 0 | pass |

All 24 comparisons to the plain worker matched the normalized message hash, prompt and completion lengths, reasoning tokens, natural stop, cycle count and strict score. All four workers passed 6/8 checks. A post-hoc check ignoring paired emphasis, boxed notation and spaces after commas accepted the orbits number. Palette still failed. We keep both strict failures. The prose checks cover length and required concepts. The code check parses the class, signatures and test structure without running generated code. The retrieval check requires the exact three lines. These checks cannot establish semantic quality, complexity or sampling parity.

The [trajectory control](../branch_probe.py) hashes every anchor, copy flag, proposal sequence, accepted count and queued token sequence inside the worker. The two instrumented workers matched its hashes on all eight tasks, including 742 reasoning tokens overall. The plain worker had no instrumentation. Total request times were 20.857 s plain, 20.858 s with hashes, 50.895 s including shadow branches and 41.026 s including expert replays. The latter two include extra diagnostic forwards. Sampling is untouched and unscored. These exploratory prompts are spent for confirmation.

## Conditional correction rank

The [probe](../branch_replay.py) observes original greedy verification choices before any acceptance clamp. It counts the first mismatch only, using the draft log probabilities for the same accepted prefix. Rank equals one plus the number of higher scores and equal scores with a lower vocabulary index. It checks that the original proposed token is the greedy winner. There were 97 corrections tied with at least one other vocabulary entry.

Of 913 windows, 423 fully accepted ordinary drafts, 463 had eligible rejections, 11 were context copies, nine were forced or at alignment boundaries, and seven were ordinary terminal windows. The remaining terminal window was a copy. Of 476 logged rejections, 13 belonged to excluded groups. No request reached its length limit. The conservative exclusions apply even if a boundary would have left the same choice.

| First rejected position | Rank 2 | 3 | 4 | 5–8 | 9–16 | 17–64 | Above 64 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 87 | 28 | 22 | 40 | 12 | 11 | 4 | 204 |
| 2 | 71 | 19 | 5 | 19 | 8 | 11 | 7 | 140 |
| 3 | 42 | 26 | 9 | 12 | 9 | 15 | 6 | 119 |

The runner-up covered 200/463 corrections across all three positions. A second branch at the root can only use the 87 first-position hits. For scale, a hypothetical free oracle that locates any rank-two rejection and predicts the entire remaining depth correctly would yield 7.32% median local progress across tasks. That calculation ignores future window shifts, boundary caps on the remaining tail and implementation costs.

## Two real proposals and two ways of charging them

The extra path recreates the committed MTP fold on a disposable cache. Its first distribution and the primary continuation must agree with the ordinary proposer. On a second copy it selects the next highest first token and proposes two more greedy tokens. A separate four-row target call checks that alternative at the original causal position and rolls back to its accepted length. The live worker always returns its ordinary target decisions. A useful alternative must agree with the subsequent live stream up to its verified extent, remaining output and next alignment boundary. Verification includes the correction or bonus. All token arrays and activations stay in memory.

A development run stopped when a detached head position disagreed with the logical history count. An alignment call can enter with two physical speculative rows still present. The replay now preserves that exact starting position and rejects other unexplained offsets. Four measured windows followed such a fold. A corrected pilot reproduced all eight trajectory hashes, rank histograms and progress counts. Only the final run contributes costs. No live cache was trimmed to satisfy the diagnostic.

| Additional queued tokens at a given start | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| Windows | 815 | 39 | 14 | 34 |

This gives 169 additional positions relative to 2,657 queued after initialization, or 6.36% pooled. Individual windows can overlap. The per-task median is much smaller because four tasks had zero gains. Median runner-up selection took 0.324 ms, selection plus detached continuation 3.218 ms, and separate target verification including cache copy and rollback 14.456 ms. The zero-progress group consumed 14.497 of 16.030 seconds of this additional work (90.44%). The copied fold and duplicate primary used only for proof are excluded from that cost.

A second estimate charges the **width** of a possible integrated verifier. At cycles 0, 67 and 173 when present, start with the real four inputs, append one or three alternative tokens to the end of a serial window, retain the anchor only and execute a dependent stock four-row forward followed by full commit. A linear suffix has different attention, recurrence and expert choices from a true sibling path. These extra rows are discarded and supply no quality or progress evidence. Only the separate causal target call determines useful progress.

All 14 sites exercised all six permutations of widths 4, 5 and 7, giving 252 timed pairs of forwards. Proof runs compared the original prefix logits, hidden states and 102 cache arrays after rollback, then 104 arrays after the dependent call. All 5,824 bitwise comparisons passed. Median first-forward times were 12.319, 14.560 and 18.308 ms. Median paired extra costs including rollback and continuation were 2.256 ms for one row and 6.069 ms for three. Cache copies for these matched width tests are outside timing.

For each task let Q be queued positions, T the plain generation rate, E extra positions and C extra seconds. Compare (Q/T + C)/(Q + E) to 1/T. Charge every non-copy attempt including misses. Within each site use the median paired elapsed difference, then the median across sites for each task. The one-row proxy charges selection and a fifth row for one extra position on a root hit. The three-row proxy charges selection, two tail proposals and widening to seven rows. The serial case charges the measured extra head and independent target call.

| Fixed starts, illustrative only | Median estimated change in local rate |
|---|---:|
| Free root branch | +1.094% |
| One extra row proxy | −12.005% |
| Three extra rows proxy | −32.395% |
| Independent serialized branch | −48.909% |

The estimator does not advance to different starting positions or simulate an online scheduler. It gives neither a deployed speedup nor a universal bound on tree decoding. Retire the unconditional runner-up branch on this setup.

## How much target time could the experts save?

The [second probe](../verifier_budget.py) isolates the effect of precomputing exact intermediates from all 40 mixture-of-experts layers. Each replay uses a fresh target cache, forces a one-draft partial acceptance and runs the next dependent stock forward with a full commit. Only the first forward changes. MLX dependencies on the live input, routing or intermediate activations keep earlier operations in the graph. The wrapper control retains all computation. The unwrapped reference and six alternatives each occupy every timing position once per site, giving 686 timed forward pairs. Separate proofs checked 20,384 arrays across capture and replay, plus 14,000 activation, route or score comparisons. All passed.

| Precomputed intermediate | Host forward, ms | First forward through evaluation, ms | Paired saving including continuation, ms |
|---|---:|---:|---:|
| Plain | 6.838 | 12.324 | 0 |
| Wrappers only | 6.909 | 12.312 | −0.021 |
| Router choices and scores | 6.438 | 11.848 | 0.526 |
| Gate and up projections including shared work | 6.378 | 9.756 | 2.568 |
| Down projection and combination | 6.616 | 10.805 | 1.496 |
| Both expert stages with live router | 6.076 | 8.263 | 4.041 |
| Entire feed-forward block including router | 5.312 | 7.859 | 4.466 |

Values are medians of within-site medians. Host time overlaps device work. Savings are paired against the unwrapped reference and cannot be added. Removing the entire feed-forward computation saved time at all 14 sites. It still left about 7.86 ms per first forward. At fixed progress a 25% rate increase needs 20% less generation time. Assigning that reduction to the measured non-copy windows requires a median 3.364 ms saving per such window (0.2 Q/T divided by non-copy calls). Reaching that solely through the feed-forward stage would require about three quarters of its measured opportunity. Focus on multiple stages together. The retrieval request spent 94% of wall time reaching the first token, so decode work alone has limited effect there.

## Reproduction

Offline, run `python3 -B branch_report.py` and `python3 -B -m unittest discover -s tests -v`. The [report](../branch_report.py) validates task hashes, trajectory and score parity, histograms, cost groups, proof counts and schedules. Raw timings in the evidence files are nanoseconds inside the replay arrays and seconds for outer request fields.

On a compatible Mac, supply a trusted checkpoint and reviewed oMLX runtime as described in the [README](../README.md). Choose a shared lock directory and a private output directory. The four guarded commands run serially and stop on a busy host. Reuse the same lock directory as any other active sweep.

```sh
set -e
: "${STATE:?Set the shared experiment state directory}"
: "${OUT:?Set a new private results directory}"
mkdir -p "$OUT"
for pair in rankbase:a ranktrace:T rank:R moebudget:B
do
  suite=${pair%:*}
  python3 -B guarded_run.py --state-dir "$STATE" -- --allow-model-code \
    --suite "$suite" --variants "${pair#*:}" > "$OUT/$suite.ndjson"
done
python3 -B branch_report.py --directory "$OUT"
```
