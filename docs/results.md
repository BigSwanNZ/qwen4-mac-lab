# Release measurements

## Decision

Keep the fixed-depth baseline. The experimental `fast-start` controller preserved all 71 paired outputs in this series, including repeated prompts. Its speed gain failed to reproduce. It also increased total time for short tasks, complete answers and long retrieval. There is no general quality or speed guarantee.

The host was an Apple M3 Ultra with 512 GiB unified memory, macOS 26.5.2, MLX 0.32.5 and oMLX 0.8.5. Both workers used the same local Qwen4-35B-A3B-oQ6e-mtp checkpoint. Other compute workloads were observed during this series. Treat these as shared-machine measurements. Load and power were not experimentally controlled.

### Scheduler compared with fixed depth 3

| Synthetic workload | Pairs | Greedy matches | Median decode change | Faster | Baseline → candidate wall seconds, summed |
|---|---:|---:|---:|---:|---:|
| 8 tasks × 2, 256 tokens | 16 | 16 | +0.94% | 10 | 33.21 → 32.13 |
| Short, strict scoring | 30 | 30 | −3.82% | 12 | 16.32 → 17.84 |
| Natural stop, thinking on | 6 | 6 | −0.11% | 3 | 37.01 → 39.12 |
| 10,607-token input × 3 | 3 | 3 | −24.97% | 1 | 26.26 → 29.64 |
| Repeat 8 tasks × 2 | 16 | 16 | −3.85% | 6 | 41.70 → 42.68 |

Both arms scored **23/30** on strict short tasks and **3/3** on long retrieval. Natural completions totaled 3,904 tokens per arm. No human preference study or independent review of the generated code was performed. The first screen predates the per-request scheduler activation marker. The four subsequent groups required it. The candidate was run through all suites for diagnostic purposes even though the first screen failed.

Each group used fresh, warmed workers with persistent prompt caching disabled. A pair uses the same case and repetition index. Generation change is 100 × (median of candidate/baseline token-rate ratios − 1). Total wall time includes prefill and response processing, excluding worker load and warmup. The long task had 6.30 s vs 6.69 s median time to first token. Three runs on one prompt provide little information about other long inputs. See [all synthetic measurements](../evidence/m3-ultra.json).

### Where verifier time goes

The profiler copied caches and interleaved ordinary verifier forwards with forwards that reused a recorded module output. It forced evaluation of the skipped inputs and compared logits and hidden states exactly in all **210/210** timed replays. No replay served a response. Values show the median of within-cycle differences in milliseconds. A positive value indicates time removed by reusing that module's output.

| Input tokens | Selected cycles | Full verifier | MoE | Sparse attention | Gated delta | Gated residual |
|---|---:|---:|---:|---:|---:|---:|
| 69 | 4 | 13.18 | 4.12 | 1.53 | 2.50 | 2.21 |
| 10,607 | 3 | 16.52 | 3.82 | 5.02 | 2.31 | 1.16 |

MoE is the leading short-case candidate. Sparse attention merits a length-controlled test. These are marginal estimates with synchronization and graph effects. Do not add them, treat them as achievable gains, infer memory saturation or attribute the entire difference to length. Prompt content also changed. See [reduced trace](../evidence/verifier-trace.ndjson).

### An isolated Metal control

At 131,072 positions, one synthetic dense attention layer used 256 MiB for BF16 KV and 70 MiB for the custom 4-bit layout. Native median time was 0.799 ms and the fused path took 0.861 ms. Relative L2 error was 0.131 against native output. Eight packing checks matched the reference codes. This format changes values. It is excluded from model trials. See [measurements](../evidence/metal-kv.json).

### Earlier engine comparison

An earlier exploratory run on this host saw +6.17% median decode speed for oMLX 0.8.6rc2 against 0.8.5 at fixed depth 3, with 16/16 matched outputs. That is an engine-version observation under different load. It is outside the 71 pairs above and the bundled data. It needs a new crossover trial before adoption. See [issue 2](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/2).

## Recompute the release tables

```sh
python3 -B verify_snapshot.py
python3 -B profile_report.py evidence/verifier-trace.ndjson
```

The snapshot supports recomputing pair statistics and checking recorded hash equality. It cannot establish the semantic quality of an answer by itself. Use the [runner](../README.md) for a fresh independent trial.
