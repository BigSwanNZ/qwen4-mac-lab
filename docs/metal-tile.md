# Metal projection tiles in the Qwen4 verifier

## Hypothesis

For small verification windows a different balance between columns per SIMD group and the number of groups can change the time spent on quantized matrix-vector products. This experiment requests two columns per SIMD group instead of four for the fused attention projections. It leaves rows per group and the engine's unrolled-kernel checks intact. A rejected tile falls back to the ordinary call. The wrapper itself incurs overhead that counts towards wall time.

The intervention is scoped to the installed oMLX 0.8.5 compatibility implementation, inside a verifier cycle and the dense fused attention function. Only 3- or 4-row windows with a 4-token block size, a 512-block budget and fewer than 2,052 keys are eligible. Other calls retain the ordinary launch. No change is made to routing, quantization, sampling or the target verifier's acceptance rules.

**Why the separate mask experiment stays separate.** The standard MLX VLM package builds a causal boolean mask for a dense prefix in some verifier paths. The installed oMLX runtime registers a different implementation at model load time. Its fused path already skips this mask. The standalone Metal kernel in `qsa_mask.py` tests the numerical idea against unpatched MLX VLM only. Its synthetic checks do not count as a model speedup. Loading the model package too early also bypasses the vision compatibility hook, so the projection experiment attaches on the first verifier call.

## Run on a trusted Mac

First follow [the runtime and model prerequisites](../README.md#run-the-model-locally). The first command checks the unpatched MLX VLM indexer with synthetic shapes. The second records verifier and cache comparisons on real model calls. The last two commands measure end-to-end performance with probing disabled.

```sh
mkdir -p runs
"$HOME/.omlx/bin/omlx-cluster-python" qsa_mask.py
python3 -B benchmark.py --allow-model-code --suite proof > runs/proof.jsonl
python3 -B benchmark.py --allow-model-code --suite audit --variants am > runs/audit.jsonl
python3 -B compare.py runs/audit.jsonl --audit --candidate m
```

## Interpretation

- The separate mask test covers 3- and 4-row calls, odd lengths, SIMD and threadgroup boundaries, and the last dense prefix.
- During the instrumented run, the original verifier and the candidate receive separate copies of the same cache. Selected full-width cycles compare logits, hidden states, exposed cache state tensors and offsets. Timing from the instrumented run is excluded. The probe does not compare every possible cache implementation or exercise every branch of cancellation and rollback.
- The audit uses a fixed-depth baseline and the candidate in two warmed workers across four deterministic suites. The 16 fixed-length pairs and six natural completions require activation. Very short answers or longer prompts in the scored suite can use the fallback. All three long-input pairs must use the original path, so their timing difference is a control for measurement variation.
- A speed conclusion requires a gain on the actual end-to-end workload and a repeat. Equality on a finite sample cannot establish quality for arbitrary use. Do not deploy an experimental patch based solely on this lab.
