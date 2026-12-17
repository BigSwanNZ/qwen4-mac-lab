# Sparse verification on a single Qwen4 stream

**Retain stock attention.** Grouping the selection and attention launches preserved outputs. On six prompts that actually used the grouped path, the first pass lost 8.40% median paired generation speed. Repeating the prompts in reverse arm order gained 3.07%. Together, the 12 pairs measured +1.20% generation speed and **0.37% more time** from request to response. Even the repeat result falls short of the project targets.

One M3 Ultra, oMLX 0.8.5, MLX 0.32.5, Qwen4-35B-A3B-oQ6e-mtp, fixed depth 3, unchanged weights and original 4,096-row outer prefill. Serial loopback requests, prompt caching off, two standard short warmups per worker. Engine versions were held fixed throughout.

## What ran

Prefill and verification take different paths. The [earlier prefill trace](cold-prefill.md) saw native multi-query scoring and gathered attention. During actual multi-row verification beyond the block budget, all ten layers used row-exact masked attention. Each query scored the completed blocks with a separate FP32 product, selected 512 blocks with a decode kernel and attended through a Boolean mask. The last zero to three unpooled tokens stayed visible. Four-row MTP windows and eight-row context copies use distinct launch counts. At 1,956 prompt tokens the entire answer stayed in the dense path.

The [probe](../sparse_probe.py) counts the actual operations at the backbone call, excluding draft-head work. In a fresh [control worker](../evidence/sparsebase.ndjson) the first token took 0.69, 0.74, 3.87, 12.17 and 24.86 s at 1,956, 2,118, 10,596, 32,466 and 64,866 tokens. All six control requests retrieved the three exact lines in order. Each generated 80 tokens. At 64,866 input tokens the entire stock request took 25.33 s. Even eliminating all work after the first token would recover less than 2% there.

## Two Metal experiments

The [isolated adapter](../sparse_kernels.py) pins both installed source files by SHA-256 and changes the row loop of the masked verifier only in a disposable process. It retains the installed projections, rotary transforms, cache appends, gate and output projection. Each query preserves its one-row FP32 index product. The selection launch runs one independent threadgroup per query with its own causal length. It retains the installed cutoff and tie rules. The first attention pass uses the original partition count and selected-key order. The second pass uses the installed reduction kernel.

* **Group** submits all query rows in one selection and two attention launches per layer. Each row keeps independent key/value reads.
* **Share** visits the union of each adjacent pair's masks. It loads a selected key and value once for the pair, then updates the eligible rows' separate softmax accumulators in order.

The installed kernel sources stay in the local runtime. The adapter fails on unknown source hashes. The [timed worker](../sparse_path.py) uses Group for eligible greedy singleton windows only, after the first stock cycle. Sampled requests, unsupported widths and windows spanning a partition-count transition keep the standard path. No replay tensors enter actual generation.

## Timing copied inputs

Each row below is one verifier snapshot across ten sparse layers. The first two columns identify the prompt length and verification width. Overlap is the mean share of 512 complete blocks present in both members of each disjoint adjacent pair. Times are medians in milliseconds across seven executions of a stage over ten independent sets of inputs. Scores use the already converted FP32 pooled bank. The read includes the masked attention computation and reduction. The columns cannot be added to predict request time.

| Prompt | Rows | Overlap | Scores | Select | Read | Group select | Group read | Share read |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,118 | 4 | 98.37% | 0.467 | 0.421 | 1.510 | 0.358 | 1.134 | 1.121 |
| 2,118 | 8 | 98.25% | 0.865 | 0.578 | 2.644 | 0.383 | 1.963 | 1.904 |
| 10,596 | 4 | 75.89% | 0.520 | 0.438 | 1.434 | 0.369 | 1.181 | 1.286 |
| 10,596 | 8 | 76.98% | 0.905 | 0.593 | 2.656 | 0.404 | 1.978 | 2.207 |
| 32,466 | 4 | 72.74% | 0.652 | 0.465 | 1.975 | 0.457 | 1.626 | 1.945 |
| 32,466 | 8 | 70.69% | 0.914 | 0.549 | 3.506 | 0.506 | 2.885 | 3.536 |
| 64,866 | 4 | 69.38% | 0.715 | 0.446 | 2.081 | 0.558 | 1.704 | 2.231 |
| 64,866 | 8 | 68.20% | 1.110 | 0.582 | 4.023 | 0.644 | 2.969 | 3.938 |

The [dependent replay](../sparse_replay.py) times one complete target forward, partial commit and the next stock forward through synchronization. Each arm starts with a fresh cache copy. The four-row case keeps the confirmed token plus two drafts, the eight-row case keeps it plus six. The next input uses the corresponding target argmax and three fixed tail tokens. The final full commit is checked outside the timer. Each arm rotates through every timing position. Below, stock is absolute time and all other entries are median paired differences against stock, in milliseconds. Negative values are faster.

| Prompt | Rows | Stock | Reuse scores | Reuse mask | Reuse read | Group | Share |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,118 | 4 | 28.769 | −0.475 | −0.404 | −1.009 | −0.312 | −0.188 |
| 2,118 | 8 | 36.559 | −1.579 | −1.551 | −2.754 | −1.491 | −1.427 |
| 10,596 | 4 | 30.125 | −0.406 | −0.411 | −0.062 | −0.344 | +0.141 |
| 10,596 | 8 | 37.980 | −1.814 | −1.768 | −2.104 | −1.652 | −1.292 |
| 32,466 | 4 | 32.645 | −0.498 | −0.452 | +0.449 | −0.442 | −0.061 |
| 32,466 | 8 | 41.339 | −2.308 | −2.290 | −2.320 | −2.202 | −1.435 |
| 64,866 | 4 | 36.725 | −0.749 | −0.771 | +2.437 | −0.653 | −0.168 |
| 64,866 | 8 | 46.934 | −2.982 | −2.929 | −1.501 | −3.698 | −2.739 |

The three reuse controls replace a single stage with that snapshot's stored output while forcing its inputs to be evaluated. This changes the dependency graph, dispatch overlap and buffer lifetimes. At 64k the four-row read control even took 2.44 ms longer. Interpret these differences as schedule-sensitive diagnostics. The offline report includes a mirror control that executes the original operations through the adapter. We selected Group before running the integrated comparison. Share had high block overlap but lost to Group in the dependent timings.

## Time to an answer

Each prompt ran on both arms, with order reversed on the second pass. All 16 pairs agreed on normalized message hash, token count and stop reason. All scored checks passed. Three new 12-line retrieval prompts measured +0.34% median paired generation speed over six pairs and **0.43% longer** wall time. All three lost speed on the first pass and gained on the second. These are correlated repeats. The 192-token long continuation was scored only for inclusion of the three required records. Its prose was truncated.

| Workload | Pairs | Median paired rate change | Wall time change | Median first token, stock → Group (s) |
|---|---:|---:|---:|---:|
| Short arithmetic, inactive | 2 | −0.72% | −1.13% | 0.085 → 0.080 |
| Dense prefix, inactive | 2 | −0.46% | +0.17% | 0.69 → 0.69 |
| New 88-record list | 2 | −4.63% | +3.55% | 0.865 → 0.870 |
| New 255-record list | 2 | +1.02% | −0.70% | 2.585 → 2.560 |
| New 432-record list | 2 | −0.04% | +0.10% | 4.30 → 4.30 |
| 10,607-token continuation | 2 | +1.20% | −0.34% | 3.885 → 3.880 |
| 32,466-token retrieval | 2 | −16.72% | +0.77% | 12.18 → 12.175 |
| 64,866-token retrieval | 2 | −8.48% | +0.29% | 24.87 → 24.89 |

Across the ten active natural-stop pairs, total wall time increased from 99.533 to 99.976 s. This includes prefill and all first-use costs. The warmed second pass saved 0.30% on those answers. Kernel timing alone would overstate the user benefit.

## Integrity checks and limits

The [six short retrieval traces](../evidence/sparse.ndjson) and [192-token continuation](../evidence/sparseedge.ndjson) covered 155 target calls, including the extra one-token boundary call at offset 10,751. That call used the fused single-row route with a mask and selection in each layer. All 7,050 sparse layer-rows went through the masked read. The dense control accounted for another 150 layer calls. All seven normalized messages, completion lengths, stop reasons and scores matched their respective stock references.

The first eligible example of each sparse width after cycle zero was replayed for each prompt. The full data include two further 10k prompts beyond the table examples. The 12 snapshots produced 504 stage measurements and 588 timed dependent sequences. Separate proof runs verified all 72 non-stock comparisons, covering 12,960 bit checks on FP32 scores, Boolean masks and per-row attention outputs and 14,976 checks on logits, hidden states and exposed cache arrays. The mask tests establish identical selected blocks and tails. All ten KV and index offsets had to agree before verification, after the window, at partial commit and after the dependent commit. The real requests retained the original acceptance decisions. These checks cover the tested inputs and cache states only.

A separate synthetic selection test used tied and repeated scores from 2,052 through 131,072 visible keys, including tails and changes in work per thread. All 168 rows matched the pinned per-row selection exactly across three launches. Of 12 distinct row-count and capacity combinations, four first launches took over 50 ms and the slowest took 119.44 ms. The median repeat took 0.309 ms. This is consistent with intermittent setup overhead. The test does not isolate compiler time or prove why a particular request was slower. The 131,072-key check only exercises the selector.

The [integrated trials](../evidence/sparsepair.ndjson) recorded 3,440 grouped four-row and 1,960 grouped eight-row layer calls. Including separate controls, all 52 deterministic pairs matched. Additional suites used fresh workers.

| Suite | Output and quality | First token, s | Paired rate change | Total seconds | Grouped layer calls |
|---|---|---:|---:|---:|---:|
| [Short answers](../evidence/sparse-quality.ndjson) | 30/30 matches, both scored 23/30 | 0.11 → 0.11 | +0.28% | 10.756 → 10.840 | 60 |
| [Natural completions](../evidence/sparse-complete.ndjson) | 6/6 matches, no semantic scoring | 0.105 → 0.105 | +0.36% | 20.987 → 20.932 | 0 |
| [Sampled answers](../evidence/sparse-daily.ndjson) | Both scored 15/15 with no truncation | 0.11 → 0.11 | Unpaired draws | 7.643 → 8.227 | 0 |

The six natural completions never reached the sparse path. The sampled requests bypass it by design. With thinking enabled, temperature 1, top-p 0.95 and top-k 20, stock and bypass produced 764 and 888 tokens respectively at median rates of 212.62 and 210.50 tokens/s. These observations check fallback behavior. They support no claim of better sampling or faster complete answers. Seven short tasks still missed their scoring rules on both sides.

Keep the unmodified verifier. The next test should measure whether a second proposal choice can produce enough additional verified tokens to pay for wider verification. Neither precomputing the same drafts nor optimizing this masked read alone has met the project targets.

## Reproduction

Run `python3 -B sparse_report.py` to validate and summarize the public records. The report checks the original prompt hashes, stock prefill step lengths, coverage, rollback evidence, arm order and baseline fingerprints. `python3 -B -m unittest discover -s tests -v` also exercises negative controls.

For hardware runs, use the pinned [local setup](../README.md#run-the-model-locally) after reviewing the model code. Use the same lock directory as other trials. The grouped variant requires the exact compatible runtime and a supported Metal device. Run in order, resuming at the deferred command if the guard returns 75. A worker receives only synthetic requests and exits after its suite. The S diagnostics deliberately include replay time and are excluded from request performance measurements.

```sh
set -e
state="$HOME/Library/Application Support/Qwen4MacLab/evidence"
out=$(mktemp -d)
measure_sparse_suite() {
  python3 -B guarded_run.py --state-dir "$state" -- --allow-model-code \
    --suite "$1" --variants "$2" > "$out/$3.ndjson"
}
measure_sparse_suite sparsebase a sparsebase
measure_sparse_suite sparse S sparse
measure_sparse_suite sparsepair aV sparsepair
measure_sparse_suite quality aV sparse-quality
measure_sparse_suite daily aV sparse-daily
measure_sparse_suite complete aV sparse-complete
measure_sparse_suite sparseedge S sparseedge
python3 -B sparse_report.py "$out"
```

The grouped worker changes only its temporary Python process. To return to stock, omit the experimental variant. No installed files or persistent inference settings are written.
