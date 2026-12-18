# What could a faster Qwen4 draft head save?

**Keep the stock verifier and head.** In a deliberately optimistic diagnostic, supplying the same proposals from a previous run increased the paired median generation rate by 20.68% across 16 pairs. The one natural-stop task took 13.26% less time. Even this control missed both project targets. It requires advance knowledge of a previous run on the same input. It is unsuitable for serving requests. The next design needs to reduce target work, increase verified progress per call, or both.

One M3 Ultra, oMLX 0.8.5, MLX 0.32.5, local Qwen4-35B-A3B-oQ6e-mtp weights, fixed depth 3, original target arithmetic and 4,096-row outer prefill. Each suite ran in a separate temporary worker after two warmups. Requests were serial with prompt caching disabled. No engine upgrade entered the comparison. Timings are observations on a shared machine.

## Holding every proposal fixed

[The diagnostic](../head_cost.py) captures one greedy pilot per synthetic task. It retains the draft arrays in worker memory. Four pairs per task alternate the first arm. Stock computes each new draft. In the other arm the worker supplies the pilot's proposals inside the verify loop, including the empty proposal when the built-in context copier takes over. Initialization still runs. The target model still verifies, chooses tokens and commits its cache. The pilot is excluded from timing.

The worker checks the input tokens to every primary verification window, window widths, copy flags, accepted lengths and the number of head calls against the pilot. Tokens stay inside the process. All 16 measured pairs agreed on the normalized response hash, length and stop reason. The four pilots and both other suites also matched the [previous synthetic reference](../evidence/moe-reuse-0.ndjson). These are repeated, deterministic, thinking-off diagnostics on four known prompts. No sampled, unseen or thinking-enabled claim follows from them.

| Task | First token, s | Median tokens/s | Paired rate change | Sum of wall time over four runs, s | Wall time saved | Estimated ms saved per cycle |
|---|---:|---:|---:|---:|---:|---:|
| Chinese prose, 192-token cap | 0.11 → 0.11 | 122.045 → 148.760 | +21.70% | 6.730 → 5.619 | 16.51% | 2.86 |
| Python, 192-token cap | 0.09 → 0.09 | 183.390 → 222.990 | +21.69% | 4.557 → 3.813 | 16.32% | 2.87 |
| 16 rack numbers, natural stop at 143 tokens | 0.14 → 0.14 | 233.835 → 279.485 | +19.37% | 3.007 → 2.609 | 13.26% | 2.68 |
| Retrieval, 10,607 input tokens, 192-token cap | 3.88 → 3.88 | 155.315 → 185.680 | +19.56% | 20.476 → 19.665 | 3.96% | 3.21 |

Each arrow shows stock followed by precomputed proposals. Generation change uses the median of paired rate ratios minus one. Estimated savings per cycle use completion tokens times the difference in reciprocal rates, divided by the cycle count, then the median across pairs. Total measured time fell from 34.769 to 31.705 seconds, or 8.81%. At long context the first token alone consumed about three quarters of the request. Both arms returned all rack lines in order and included all three required retrieval lines. Prose and Python were truncated and unscored. The natural-stop result covers one repeated task. Pilot reuse measures an opportunity at fixed proposals, with instrumentation overhead and possible changes in overlap. It gives no mathematical bound on a better proposer.

## Where the time is spent

[Timing probe](../latency_probe.py) · Two passes over the same four tasks, rotating arm order by task and reversing on the second pass. Across 32 requests, all 2,104 window widths, proposal sources and accepted lengths matched the corresponding stock traces. The long request also triggered one extra single-token boundary forward per run. The probe includes all eight such calls.

| Task | Async cycle including gap | Target through decision | Inside target, forward call | Head submission | Cache work | Wait at next entry in separate run | Target through decision after that wait |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chinese prose | 15.74 | 13.52 | 7.80 | 1.31 | 0.49 | 2.05 | 12.22 |
| Python | 15.75 | 13.40 | 7.71 | 1.37 | 0.43 | 2.03 | 12.15 |
| Rack numbers | 15.91 | 13.66 | 7.22 | 1.26 | 0.30 | 1.99 | 12.32 |
| Retrieval | 19.26 | 16.68 | 10.13 | 1.64 | 0.38 | 2.14 | 15.09 |

Values are mean milliseconds per verify cycle. Each span includes the gap since the preceding call, with a zero gap on the first. The native backbone counter includes pending proposal work through the greedy decision. The forward call is nested within that counter and can overlap GPU execution. Head submission measures host time. None of these columns isolates device execution. Cache work includes host rollback and can defer GPU work until the next forward.

* Waiting for drafts on entry exposed roughly 2 ms and reduced paired median decode rate by 3.55% versus the asynchronous trace.
* Also forcing target logits and hidden states immediately after the forward reduced it by 5.18%.
* Waiting immediately after draft dispatch reduced it by 7.18%. That barrier lies inside the head timer.

These interventions disturb overlap. Adding their waits would double-count work. With the entry wait in place, the target still occupied 12.15–15.09 ms. A 25% rate gain at unchanged accepted lengths needs roughly 20% less time per cycle, about 3.1–3.9 ms here.

## Does partial acceptance make recurrent rollback expensive?

[Recurrent probe](../gdn_probe.py) · On 263 actual cycles, 165 partial commits invoked all 30 deferred gated delta network (GDN) state reconstructions, or 4,950 of 7,890 layer records. Six cycles were seven-token context copies. Three of those copies were partial. Reconstruction counts describe requests for lazy state values. The timing below includes a dependent verifier forward to charge that work.

Each task provided three genuine four-row inputs, taking the first eligible non-copy window at or after cycles 3, 11 and 23. Retrieval used cycle 12 in place of 11. Each replay starts from a fresh copy of the cache. We force each accepted count 0–3 and retain the confirmed token as well. The next input uses the corresponding greedy prediction from the first forward and the same three draft tokens as a controlled tail. This tests prefixes even when the live request chose a different length. Cycle indices start at zero.

* Stock defers recurrent reconstruction until partial commit.
* Eager records all intermediate recurrent states during the first forward.
* Ready uses exact states saved from the stock proof for that prefix, charging no production or storage cost. It tests how much a perfectly selected checkpoint might save. Full acceptance needs no reconstruction.

Proof runs compared logits, hidden states and 102 cache arrays after rollback and after the next forward with full commit. Checks cover recurrent and convolution state, PLE history and convolution, KV, index keys and positions. All ten KV/index offset pairs had to advance and rewind to the expected positions. All 84 comparisons passed, covering 17,472 bitwise array checks. Timing runs were separate. No replay supplies a user response.

| Task | Live MTP windows accepting 0 / 1 / 2 / 3 | Eager minus stock, ms | Ready minus stock, ms |
|---|---:|---:|---:|
| Chinese prose | 45 / 27 / 13 / 13 | −0.094 | −0.415 |
| Python | 10 / 15 / 10 / 30 | +0.029 | −0.267 |
| Rack numbers | 1 / 0 / 3 / 33 | +0.243 | −0.047 |
| Retrieval | 14 / 17 / 7 / 19 | +0.005 | −0.293 |

Each timing spans the first target forward and evaluation, rollback and the next stock target forward through synchronization. Copying, proof checks and final cleanup are outside timing. Within each capture and prefix we rotate through every arm order, with 12 repetitions and shuffled prefix order. The 1,584 timed sequences include the stock arm. We take the median paired time difference for each task and prefix, then weight by that task's actual head-window counts. Ready contributes zero for full acceptance. Seven-token copies have no four-row replay and are excluded from the weighting. These are estimates for one changed commit, with correlated observations. Eager recording cost an extra 0.26–0.33 ms on full acceptance. Even precomputed states saved at most 0.42 ms on the observed mixes. Stop work on selective checkpoints for this configuration.

During development a fixed capture index selected a copy window, and a single-forward assumption missed the extra boundary call. Both attempts were discarded. The final probes skip copies for state replay and count boundary work in the complete cycle. The published runs each start from a fresh worker.

## Reproduce

Run the offline checks from the repository root with Python 3.11 or newer.

```sh
python3 -B rollback_report.py
python3 -B -m unittest discover -s tests -v
```

To collect a new diagnostic on the pinned runtime, review the local checkpoint code first. Use the same lock directory as other local trials. The three guarded commands run serially and exit 75 on a resource deferral. A fresh report requires the same task and response fingerprints as the published reference.

```sh
set -e
out=$(mktemp -d)
state="$HOME/Library/Application Support/Qwen4MacLab/evidence"
for pair in gdn:D latency:L ceiling:U; do
  suite=${pair%:*}
  python3 -B guarded_run.py --state-dir "$state" -- --allow-model-code \
    --suite "$suite" --variants "${pair#*:}" > "$out/$suite.ndjson"
done
python3 -B rollback_report.py "$out"
```

[State replays](../evidence/gdn.ndjson) record the prefix, mode, first-forward and remaining nanoseconds for each repetition. [Cycle traces](../evidence/latency.ndjson) use the ordered fields in `latency_probe.FIELDS`, with durations in nanoseconds. [Proposal controls](../evidence/ceiling.ndjson) retain aggregate counts, response digests and request timings. The runner restricts these diagnostics to synthetic tasks. The GDN request timers include the cost of replay and must be excluded from speed comparisons.
