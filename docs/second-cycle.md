# Reference drafts and verifier costs on Qwen4

One Mac Studio with an M3 Ultra, 512 GiB of unified memory, macOS 26.5.2 and MLX 0.32.5. The checkpoint was `mlx-community/Qwen4-35B-A3B-oQ6e-mtp`. All requests were serial, with separately warmed local workers and fixed MTP depth 3. The control `a` ran oMLX 0.8.5. Worker `e` used 0.8.6rc2 extracted from the digest-pinned wheel into a temporary directory.

## Decision

Retain the installed configuration. The most useful prototype reduces verifier cycles when generating a series of closely related code files. Gains shrank on new workloads, and changing numeric records made the original prototype slower. This is an opt-in experiment for a single local batch.

| Workload | Comparison | Matched | Paired decode | Total request time | Time saved |
|---|---|---:|---:|---:|---:|
| Eight prompts twice, 256 tokens each | a → e | 16/16 | +6.11% | 26.14 → 24.75 s | 5.32% |
| Short tasks | a → e | 30/30 | +4.90% | 10.73 → 10.97 s | −2.16% |
| Natural completions | a → e | 6/6 | +6.41% | 21.01 → 19.81 s | 5.69% |
| 10,607-token retrieval | a → e | 3/3 | +7.95% | 16.70 → 16.38 s | 1.94% |
| 32,477-token retrieval and generation | a → e | 2/2 | +8.84% | 38.34 → 37.43 s | 2.38% |
| 64,877-token retrieval and generation | a → e | 2/2 | +9.89% | 66.24 → 64.73 s | 2.28% |
| FIFO classes, exploratory | a → y | 4/4 | +27.32% | 18.28 → 14.93 s | 18.35% |
| Stack and moving window classes, new prompts | a → y | 8/8 | +17.92% | 33.47 → 29.07 s | 13.14% |
| Same new prompts, same engine | e → y | 8/8 | +11.41% | 31.73 → 29.07 s | 8.37% |
| Changing numeric JSON | a → y | 4/4 | −17.43% | 9.59 → 11.19 s | −16.72% |
| Stack and moving window, installed engine only | a → r | 8/8 | +11.96% | 33.40 → 30.80 s | 7.80% |
| Stack and moving window, edit filter | a → n | 8/8 | +11.32% | 33.32 → 29.88 s | 10.32% |
| FIFO, edit filter on reused tasks | a → n | 4/4 | +31.75% | 18.27 → 14.56 s | 20.29% |
| FIFO, filter at the same engine | e → n | 4/4 | +25.62% | 17.33 → 14.56 s | 15.96% |
| Changing numeric JSON, filter | e → n | 4/4 | −0.15% | 9.13 → 9.14 s | −0.19% |
| All FIFO, YAML and JSON, filter | a → n | 12/12 | +5.87% | 33.72 → 29.12 s | 13.64% |

Decode is the median of matched per-request rate ratios minus one. Time saved is one minus the ratio of summed loopback request times. Includes first-token waiting and each family's first completion. Excludes worker startup, wheel extraction and two common warm-ups. Rates are engine-reported. A difference between two medians need not equal the median paired difference. Prompt content and settings were identical within pairs. Series alternate worker order or rotate the first worker. The three-worker exploratory series keeps `e` in the middle. Comparisons that share controls are correlated.

Matching requires equal normalized message hashes, completion lengths and stop reasons. Only random tool invocation IDs are removed. Both engines scored 23/30 on the short checks and retrieved all requested long records. The eight new code responses on each worker passed syntax, class name, required method, constructor default and test-count checks. Generated programs were never executed. A matched answer can still be wrong. No claim of general quality equivalence follows from this sample.

In a separate sampled run with thinking enabled, temperature 1, top-p 0.95 and top-k 20, both engines scored 15/15 with zero truncations. The workers produced different lengths (895 and 928 tokens total). Each prompt had one draw per engine. Treat these as a smoke check only. The reference proposer stays disabled for sampled requests.

## How reference speculation works

[The proposer](../reference_draft.py) observes committed IDs in the first job of one explicit series. It keeps at most 8,192 reference tokens for lookup. Each subsequent job gets its own prompt with no past answer appended. A six-token suffix selects candidate positions. The longest backward match over at most 48 tokens selects a continuation of at most 7 or 15 tokens, bounded by the engine's verify support and the remaining generation budget. A longer stock proposal takes precedence. The target still scores every proposed span, commits accepted tokens and rolls back its own caches. All extensions are local to the worker. Reference proposals only run for singleton greedy requests.

The first implementation `y` reduced verification cycles from 1,981 to 1,538 on the new code tasks. The edit-aware `n` applies at most six short token substitutions inferred from prompt differences to a disposable copy of the seed. Insertions, deletions, inconsistent mappings and large changes turn lookup off. This also loses useful matches. Retain both runs to measure that tradeoff. Only the initial `y` run on the stack and window tasks counts as a fresh check.

### Try a related local batch

Use Python 3.11+ and the [trusted runtime prerequisites](../README.md#run-the-model-locally). Each line on stdin must be an object containing only a prompt, a boolean thinking choice and an integer token limit. Use 2–64 related requests per invocation. The CLI fixes greedy decoding. A batch is one private trust domain. Never run the reference extension on a shared service. The local output includes raw answers. Keep that output private.

```sh
state="$HOME/Library/Application Support/Qwen4MacLab/evidence"
python3 -B guarded_run.py --state-dir "$state" -- --allow-model-code \
  --suite local --variants y --download-rc <<'JOBS'
{"prompt":"Implement a bounded Python class CedarQueue with a default capacity of 32 and unit tests.","thinking":false,"max_tokens":1600}
{"prompt":"Implement a bounded Python class BirchQueue with a default capacity of 33 and unit tests.","thinking":false,"max_tokens":1600}
JOBS
```

Use `a` without the wheel option for the installed control, `e` for the RC control, `y` for RC reference proposals or `n` for the edit filter. Use `r` without a wheel option for reference proposals on the installed runtime. Its timing above is a later repeat of the same eight code tasks. The worker is removed on exit. The launcher creates temporary loopback servers and requires trusted local users. It makes no service configuration changes. Normal use of the installed service is the rollback path.

## Where isolated gains disappeared

* **Routed MoE.** [Layer replay](../moe_probe.py) materialized 40 expert inputs at each of six verifier cycles. Five variants ran in shuffled order for seven timed repetitions plus a warm-up. All 8,400 measured layer outputs matched the live values exactly. Compiling per layer reduced the median time for 40 independent calls from 4.518 to 4.151 ms. [The integrated graph](../moe_graph.py) also passed 2,600 tensor comparisons in 25 copied-cache verifier replays with 1,000 layer activations. An uninstrumented 16-pair screen gave −0.25% decode and 26.168 → 26.171 s wall time. Graph scheduling and overlap limit what the replay can predict.
* **Draft vocabulary.** The custom compact, wide and full paths reused the original 8-bit head rows for proposal only. The full target vocabulary always verified the outputs. All 48 comparisons against `e` matched. Median changes were −2.00%, −0.65% and −4.94%. Dropping rows alone did not pay for the altered draft path.
* **Long input.** With 64,877 prompt tokens, the first token took a median 24.86 s on `a`. With 32,472 tokens in a separate repeated-document trial, three changed questions took 37.76 s without prefix reuse, 3.36 s with the existing paged SSD mechanism and 3.28 s with another 8 GB of hot cache. All 24 retrieval outputs across both lengths and three configurations passed. Timings exclude the first document load here only. Cache reuse cannot accelerate an unrelated cold document.

## Recompute or reproduce

```sh
python3 -B experiments.py
python3 -B -m unittest discover -s tests -v
```

The offline report uses [public synthetic records](../evidence) and the Python standard library. To collect fresh measurements use the state directory above and run the following commands in order. The launcher acquires an exclusive lock, checks CPU, memory, disk and available GPU readings, and returns 75 if busy. Three and four workers require roughly 185 and 240 GiB of available memory under this guard. The GPU check is best effort. Specify a local pinned wheel with `--wheel PATH` to avoid fetching the RC.

```sh
mkdir -p runs
run_trial() {
  python3 -B guarded_run.py --state-dir "$state" -- --allow-model-code \
    --suite "$1" --variants "$2" --download-rc > "runs/$1-$2.jsonl"
}
run_trial audit ae
run_trial daily ae
run_trial held evwz
run_trial longdecode ae
run_trial followup alt
run_trial series aey
run_trial refcheck aey
run_trial refcheck ar
run_trial refcheck aen
run_trial series aen
run_trial moe p
run_trial proof g
run_trial held ag
python3 -B compare.py runs/audit-ae.jsonl --audit --candidate e
python3 -B compare.py runs/refcheck-aey.jsonl --baseline e --candidate y
```

Report mismatches even if a faster path appears promising. The synthetic suites, reused groups, single host and small samples support engineering triage. Use new prompts and independent timing before shipping any optimization.
