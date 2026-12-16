# Can a reference proposer stop early when it loses?

**Reject the cutoff as a general speedup.** Reducing the number of reference proposals recovered 0.32 seconds on changing numeric tables but lost 0.48 seconds on related code. Across all 24 requests the cutoff cost 0.13 seconds relative to ungated references. Keep oMLX 0.8.5 at fixed depth 3. The experiment does not qualify for independent confirmation.

## Where the verifier spent time

We observed the installed engine on 12 previously used synthetic requests per worker. The table includes only the three changed requests after the first answer in each family. The stock column covers head cycles only. The other columns cover additional reference cycles only. Each cell gives accepted draft positions over submitted positions and milliseconds per committed token.

| Discovery family | Stock head, width 3 | Reference, width 7 | Reference, width 15 |
|---|---:|---:|---:|
| FIFO code | 2,095/2,361 · 4.21 | 704/910 · 3.04 | 1,328/1,680 · 2.63 |
| YAML | 643/681 · 4.00 | 266/399 · 3.44 | 226/315 · 2.74 |
| Changing records | 1,050/1,059 · 3.85 | 668/1,456 · 4.67 | 158/495 · 5.71 |

[The diagnostic](../cycle_trace.py) times the host call for each singleton verification cycle, including the next proposal and asynchronous overlap. It groups by the source being verified. The denominator sums the accepted prefix plus one target correction or bonus per cycle. Positions after the first mismatch count as unused, even if never examined by the acceptance loop. Separate boundary tokens and initial tokens are reconciled with the runtime but excluded from this denominator. One 15-token proposal was replaced by the native head at a cache boundary. The diagnostic excludes that proposal from the reference totals. The original counter-only prototype would have counted it.

These are descriptive costs on different segments of the answer. They do not measure isolated GPU kernels. Wider drafts can save cycles on code and still hurt tables where native acceptance is already high. The engine's own copy decisions also depend on previous acceptance. Resuming native proposals need not restore the original native path immediately.

## Frozen intervention and fresh requests

All three workers used the same installed 0.8.5 runtime, MLX 0.32.5, Qwen4-35B-A3B-oQ6e-mtp checkpoint and fixed depth 3 on a 512 GiB M3 Ultra. The stock worker is `a`. The [reference extension](../reference_draft.py) is `r`. Variant `s` adds the following rule, chosen on the discovery data before running the new cases.

* Read the runtime counters after each dispatched reference. Test disjoint groups of six reference windows. If fewer than 45% of their submitted positions were accepted, disable only the extra reference source for the next 192 committed IDs seen by the proposal hook.
* Allow stock context copying and the MTP head throughout. Reset counters on each request. Ignore stock proposals and boundary replacements in the acceptance sample. Never change target scores, rollback or the sampler.
* Use the first response in each family as its only reference. Count its full cost. Subsequent prompts contain no earlier answers. Discard the seed before starting the next family.

Three families of four new tasks each ran once, then again in reversed worker order per prompt with fresh seeds. The first worker rotates between prompts. Each worker had two common warm-ups. The requests are serial, greedy, thinking off on all three arms, no prefix hits, 1,792-token ceiling, natural stop required. The diagnostic ran on fresh workers after the timing pass. The timing pass had no cycle or routing trace. All three arms record ordinary runtime stats. The two extensions additionally log proposal lengths and the cutoff logs its pauses.

| Timed group | Pairs | Median paired decode, r / a | Median paired decode, s / a | Total seconds a → r → s | Median first token a → s (s) | Time saved s vs a |
|---|---:|---:|---:|---:|---:|---:|
| All, seeds included | 24 | −0.22% | +0.13% | 71.804 → 70.186 → 70.321 | 0.130 → 0.130 | 2.07% |
| First pass | 12 | +0.59% | +1.23% | 35.873 → 35.094 → 35.600 | 0.130 → 0.130 | 0.76% |
| Reverse repeat | 12 | −0.48% | +0.13% | 35.931 → 35.092 → 34.720 | 0.135 → 0.135 | 3.37% |
| Circular buffers | 8 | +10.68% | +8.26% | 43.642 → 40.459 → 40.940 | 0.130 → 0.130 | 6.19% |
| Changing counts | 8 | −8.45% | −6.45% | 18.220 → 19.791 → 19.471 | 0.140 → 0.140 | −6.87% |
| Unrelated short tasks | 6 | +0.26% | +1.27% | 1.204 → 1.203 → 1.182 | 0.085 → 0.080 | 1.87% |
| Retrieval, 10,915 tokens | 2 | −0.19% | −0.19% | 8.739 → 8.732 → 8.729 | 3.990 → 3.995 | 0.11% |

The [full measurements](../evidence/gate-mixed.ndjson) show 3,718 → 3,398 → 3,382 verification cycles. Eight pauses on the tables reduced proposals from 98 to 58. Eight more on the code reduced them from 486 to 434. Neither extra proposer fired on unrelated inputs. Small changes there illustrate timing variation. The three changed numeric tasks cost 11.53%, 8.44% and 6.42% more total time with the cutoff than with stock. One short multiples task cost 0.37% more. No further tuning on this test set is planned.

The [independent cycle trace](../evidence/gate-trace.ndjson) explains why a six-window cutoff was too late. On the changing tables, width-7 references in `s` accepted just 7 of 189 positions, costing 15.88 ms per committed token. The stock head accepted 1,108 of 1,122 positions at 3.88 ms. On the circular buffers those reference windows accepted 800 of 1,197 positions at 3.46 ms against 4.45 ms on the stock head. Window counts, pause counts, normalized messages, and total cycle counts reproduced on all timed prompts. The independent replay checks the pause duration against the sequence of actual committed lengths.

Rate change is the median of matched per-request rate ratios minus one. Time saved uses summed loopback durations including prefill and excluding worker startup and warm-up. The two passes measured stability on one set of new tasks. The [separate runtime crossover](second-cycle.md) measured +6.41% decode and 5.69% less time on six natural answers with 0.8.6rc2. No runtime upgrade contributes to the table above.

## Quality

All 24 paired messages on each candidate matched the stock normalized hash, completion length and stop reason. Each arm passed 22/24 strict checks. Both retrieval runs and all eight JSON value checks passed. The code checks validate syntax, class, required methods, constructor default and test count without executing generated code. The same hexadecimal conversion failed on every arm in both passes. A separate local replay reproduced the hash and confirmed the first integer was 10 instead of 42. Matching outputs alone cannot establish correctness.

In a [sampled safety check](../evidence/gate-sample.ndjson), the greedy warm-up populated a seed in `s`. All 15 subsequent sampled requests bypassed the extension and logged zero reference proposals and zero pauses. Thinking was enabled at temperature 1, top-p 0.95 and top-k 20 with the same 1,024-token limit on both workers. Each scored 15/15 with no truncation. Stock and `s` respectively generated 864 and 830 tokens, had 0.11 s median first-token times, 200.86 and 193.48 median tokens/s and 8.168 and 8.027 s total time. These are different draws with one sample per task. They only check the bypass path and cannot establish a speed or quality advantage.

## Are the same experts being read repeatedly?

A separate [routing diagnostic](../route_trace.py) observed the top-eight choices entering the routed down projection for all 40 layers on each of 1,524 verification cycles from `r`. The 12 messages, cycle sources, widths, accepted counts and boundaries matched the discovery run. Only counts and estimated packed sizes leave the worker. The trace contains no token or expert IDs. It covers 60,960 layer calls and 3,184,000 expert selections.

Each selected expert contributes its routed gate/up and down weights, scales and biases. We count values once per row, then once per pair of adjacent rows, then once per entire window within a layer. The two percentages show how much packed weight data is repeated relative to the per-row calculation. The same expert requires a separate product for each input. Shared experts, router weights, activations and cache traffic are outside this calculation.

| Source | Verified rows | Windows | Selections | Duplicate bytes in adjacent pairs | Duplicate bytes across window |
|---|---:|---:|---:|---:|---:|
| MTP head | 4 | 891 | 1,140,480 | 17.19% | 32.02% |
| Stock copy | 8 | 69 | 176,640 | 13.45% | 40.05% |
| Reference | 6 | 3 | 5,760 | 10.83% | 33.16% |
| Reference | 8 | 395 | 1,011,200 | 16.16% | 43.66% |
| Reference | 16 | 166 | 849,920 | 16.63% | 55.97% |

On the three seeds alone, with no reference proposals, 599,040 head selections reduced to 405,379 distinct layer-window selections, for 32.33% repeated packed bytes. This is a logical reuse opportunity. Apple GPU caches may already serve repeated reads. A new kernel also has to pay for grouping, extra registers and writing outputs back to the original slots. No physical bandwidth or speed improvement has been measured here.

The [route records](../evidence/gate-routes.ndjson) store totals in the order defined by `route_trace.FIELDS`. The last scope counts unique selections in the prefix that ultimately committed. It is a hindsight diagnostic only. All positions were evaluated by the original verifier.

## Reproduce

Use the [trusted runtime prerequisites](../README.md#run-the-model-locally). The three-worker runs need at least 185 GiB of available memory under the shared guard. Run jobs serially. Exit code 75 means the resource check or lock deferred the trial. The reference extension is confined to a single isolated batch and must never be attached to a shared service.

```sh
set -e
state="$HOME/Library/Application Support/Qwen4MacLab/evidence"
mkdir -p runs
run_reference_trial() {
  python3 -B guarded_run.py --state-dir "$state" -- --allow-model-code "$@"
}
run_reference_trial --suite series --variants ar --cycle-trace > runs/gate-discovery.ndjson
run_reference_trial --suite mixed --variants ars > runs/gate-mixed.ndjson
run_reference_trial --suite mixedtrace --variants ars --cycle-trace > runs/gate-trace.ndjson
run_reference_trial --suite series --variants r --cycle-trace --route-trace > runs/gate-routes.ndjson
run_reference_trial --suite daily --variants as > runs/gate-sample.ndjson
python3 -B reference_report.py --dir runs
```

Use `python3 -B reference_report.py` to replay the published counters offline. The checker rejects missing or extra cases, broken pairing, invalid seeds, mixed trace settings, mismatched counters and gate decisions inconsistent with the observed path. No deployment or rollback is required. Quitting the isolated workers removes the experimental hooks.
