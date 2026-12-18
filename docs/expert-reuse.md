# Sharing packed expert weights across four verification rows

The stock checkpoint selects eight experts per row from a pool of 256 at each of 40 layers. In the four workloads below, 35% of selections repeated an expert within a layer and verification window. Could a single Metal thread group read that expert once and compute the products for multiple rows?

**Keep the installed verifier.** The fastest isolated combination cut elapsed time by 2.61% on the routed expert block. It lost time on fresh end-to-end requests. This experiment used the same oMLX 0.8.5 runtime on both sides, fixed MTP depth 3, MLX 0.32.5 and Qwen4-35B-A3B-oQ6e-mtp on one 512 GiB M3 Ultra. The [earlier RC crossover](second-cycle.md) measured a separate engine effect. No engine upgrade is part of this test.

## How it works

[The Metal prototype](../expert_reuse.py) maps each group of 32 routed slots to bit masks on the GPU. A leader owns either two matching inputs or up to four. For each fragment of eight Q6 values, one lane reads six packed bytes plus scale and bias and applies the installed dot arithmetic to each input. Each result is written back to its original row and top-eight slot. The shared expert, router, down projection, score order and final reduction use the installed implementation. Only gate/up projections share weights explicitly. The prototype retains every target row.

The runtime supplies its own Metal helpers at compile time. The replay makes a thread-private overload of the installed packed dot operation, preserving its arithmetic. The custom layout requires Q6 affine groups of 64, 2,048 input channels, 512 intermediate channels per expert and the checked Q8 shared path. The optional bound variants reuse the native dispatch plan's contiguous views. All three weight, scale and bias arrays must start at the same addresses as the respective complete backing arrays. The worker retains those full arrays throughout the trial. An incompatible layout or missing dispatch invalidates the run.

## Four replay runs

Each worker generated synthetic Chinese prose, Python code, a new 16-line arithmetic table and a 10,607-token retrieval prefix. We captured four-row head windows beginning at cycles 3, 11 and 23, using the next eligible window after a stock copy. Each capture includes all 40 layers. These are 12 different windows, repeated across four workers. One pass contained 15,360 expert selections and 9,984 distinct layer-window selections. The 35% repeated fraction measures logical selections. It gives no direct measurement of DRAM traffic or cache hits.

[The replay](../reuse_probe.py) materializes the actual layer inputs, then evaluates 40 independent calls in one batch. It shuffles the comparison order, warms up twice and times nine repeats. Each repeat includes host dispatch and evaluation through completion. Relative time change is the median of within-window medians of candidate/stock time ratios minus one. Absolute times below are medians of all 108 observations. **Negative time changes are faster** in the replay tables. Timing stops before checking every returned array against the reference.

### Initial screening

| Method | Full routed block, run 0 | Full routed block, run 1 |
|---|---:|---:|
| Native kernel through the wrapper | +0.32% | +0.03% |
| Reordered output tiles only | +3.47% | +4.52% |
| GPU sort with no explicit weight reuse | +6.92% | +6.06% |
| GPU map, up to two inputs | +8.34% | +7.49% |
| GPU map, up to four inputs | +13.40% | +12.11% |
| Four inputs, narrower tile | +9.49% | +7.43% |
| Inline SIMD vote, two inputs | +4.98% | +5.24% |
| Inline vote, four inputs | +10.56% | +11.72% |
| Inline vote, four inputs, narrower tile | +6.03% | +5.34% |

On the first run the two-input map alone took 0.279 ms per 40 layers. Precomputing it outside the timed interval reduced the isolated gate/up duration by 12.63%. Charging the map in that same trial changed the result to +0.05%. Inlining a SIMD vote avoided the extra dispatch and saved 12.44% on gate/up, yet the full routed block took longer. A pilot with only the separate-map variants also lost on the full block. A synthetic grid test caught a missing shared-expert grid factor during development. The published measurements use the corrected launch.

### Where the apparent gain disappeared

Run 2 isolated the producer and consumer of gate/up. The same inline two-input kernel ran in all four scopes.

| Scope | Stock, ms | Inline vote, ms | Paired elapsed change |
|---|---:|---:|---:|
| Precomputed routing, gate/up only | 2.825 | 2.502 | −11.83% |
| Precomputed routing, gate/up plus down/combine | 4.116 | 3.809 | −7.77% |
| Live routing plus gate/up | 3.127 | 3.286 | +4.91% |
| Live routing through down/combine | 4.538 | 4.810 | +5.84% |

The sign changed when routing ran in the same evaluation. Even the unchanged stock gate/up kernel took 4.60% longer in the full block when given complete weight arrays in place of the runtime's native bindings. This control prompted run 3. These tests isolate a dependency on how the graph is submitted. They do not identify the physical cause within the driver or GPU.

| Run 3 with native bindings | Full routed block, ms | Paired elapsed change | Windows faster |
|---|---:|---:|---:|
| Stock | 4.445 | — | — |
| Reordered tiles | 4.394 | −1.39% | 11/12 |
| Sorted slots | 4.390 | −1.81% | 12/12 |
| Inline vote, two inputs | 4.364 | −2.23% | 12/12 |
| Inline vote, four inputs, narrower tile | 4.360 | −2.51% | 12/12 |
| GPU map, two inputs | 4.351 | −2.61% | 12/12 |

The two-input map with native bindings was selected on these results. Its small lead over other variants is exploratory. No further variant was selected using request timings.

## Verification and integration

Across all four runs the GPU masks agreed with an independent CPU oracle on 5,760 maps. All 371,520 timed output arrays passed bit comparisons, including repeated masks, gate activations and layer outputs. These are correlated checks. The replayed tensors never supplied an answer. Request rates and wall times from these instrumented runs include replay work and are excluded from performance claims.

[The integration](../expert_path.py) changes only four-row singleton verification calls in a disposable worker. Before timing it, we used independent cache copies for the original and candidate on 69-, 1,994- and 10,607-token prompts. All 25 comparisons passed, with 1,000 grouped layer calls and 2,600 array comparisons covering logits, hidden states and exposed cache state. We then exercised accepted lengths 0–3 on each prompt using the native rollback routine. All 2,550 post-rollback cache arrays agreed. All ten sparse layers on each copy advanced by four positions and returned to the expected accepted prefix in both the KV and index caches.

## Request timing

The integrated worker `P` used the GPU map with two-input sharing and native bindings. The control `a` used stock oMLX. Two warmed, loopback-only workers ran serial requests, with prefix caching off, no replays or per-cycle timing, one candidate activation marker per request and a dispatch-count check. Worker startup and two common warm-ups per worker are excluded. We ran six new tasks in alternating order and reversed the order on a second pass. The existing four-suite audit and sampled check each used fresh workers.

| Task | Pairs | Median paired decode change | Median first token, s | Total time, s | Quality checks, both |
|---|---:|---:|---:|---:|---:|
| Six new prompts twice | 12 | −0.96% | 0.105 → 0.105 | 20.251 → 20.362 | 12/12 |
| Fixed 256 tokens | 16 | −1.40% | 0.09 → 0.09 | 26.158 → 26.511 | Unscored |
| Short tasks | 30 | −1.02% | 0.11 → 0.11 | 10.766 → 10.814 | 23/30 |
| Natural completions | 6 | −2.10% | 0.105 → 0.11 | 22.222 → 22.756 | Unscored |
| Retrieval with 10,607 input tokens | 3 | −0.69% | 3.88 → 3.88 | 16.728 → 16.789 | 3/3 |

Here a negative **rate** change means slower generation. Each rate change is the median of the paired candidate/control token-rate ratios minus one. Across all 67 deterministic pairs the normalized message hashes, completion lengths and finish reasons matched. The two passes on the same fresh prompts measured −2.13% and −0.13% decode change. Only the first pass was unseen. The checks include string and retrieval comparisons and a static code contract. No generated code was executed. The seven short-answer misses on each side and unscored cases limit conclusions about correctness.

In a separate sampled check with thinking enabled, temperature 1, top-p 0.95, top-k 20 and the same 1,024-token limit, both arms scored 15/15 with no truncation. Median first-token time was 0.11 s on each. Median generation rates were 204.27 and 204.43 tokens/s. Stock produced 887 tokens in 8.262 s and the candidate 837 in 8.064 s. There was one draw per task on each arm. The unequal lengths make this unsuitable as a speed comparison or a general quality guarantee.

The isolated timings can overlap independent layers. The actual verifier depends on the preceding layer and shares a schedule with attention, recurrence, sampling and the draft head. Aggregate replay savings therefore cannot be treated as a forecast of user latency. Even the best microbenchmark recovered only about a tenth of a millisecond for 40 calls. Retire this configuration for this checkpoint and machine.

## Reproduction

Use the [trusted local runtime](../README.md#run-the-model-locally) and an available Apple Silicon host. The stock checkpoint and oMLX installation are required. The Metal code depends on private interfaces of the tested version. Run serially in a private output folder. The shared guard checks the lock, memory, disk, CPU and available GPU counters. A busy host exits with code 75. Check replay equality and rollback coverage before running the integrated comparison. All experimental code lives in temporary processes. Exit the workers or omit `P` to use the installed path.

```sh
set -e
state="$HOME/Library/Application Support/Qwen4MacLab/evidence"
mkdir -p runs
run_expert_trial() {
  python3 -B guarded_run.py --state-dir "$state" -- --allow-model-code "$@"
}
for i in 0 1 2 3
do
  run_expert_trial --suite reuse --variants p --reuse-round "$i" > "runs/moe-reuse-$i.ndjson"
done
run_expert_trial --suite proof --variants P > runs/moe-pair-proof.ndjson
run_expert_trial --suite paircheck --variants aP > runs/moe-pair-fresh.ndjson
run_expert_trial --suite audit --variants aP > runs/moe-pair-audit.ndjson
run_expert_trial --suite daily --variants aP > runs/moe-pair-sample.ndjson
python3 -B reuse_report.py --dir runs
```

[The offline report](../reuse_report.py) defaults to the published synthetic measurements in [evidence](../evidence). It recomputes the shuffled measurement order, per-capture medians, per-task latency changes, repeat agreement and coverage checks. It can validate recorded equality flags and counters. Reproducing the actual array comparisons requires the local runtime and weights.
