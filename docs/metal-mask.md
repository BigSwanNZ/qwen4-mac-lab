# Dense-prefix Metal mask experiment

## Hypothesis

In single-request Qwen4 speculative verification, a short prefix can fit entirely within the attention indexer's block budget. When that happens, every complete block is visible to a causal query. Selecting and scattering the indices cannot alter the resulting boolean mask. In a lazy computation graph the selected indices need not be consumed by the mask.

The candidate keeps indexer updates, target projections, ordinary attention, softmax precision, draft depth and cache commit logic in the installed engine. It writes one boolean per position directly from the original exclusive query ends. The worker does not rewrite the installation or the model.

| Condition | Path |
|---|---|
| Single unpadded row, 3 or 4 query positions, 4 tokens/block, 512 blocks, up to 2,051 keys, in the verifier | Candidate mask |
| Sparse region starting with 2,052 keys, padded or multi-request batches, other shapes, outside verification | Installed engine |

The restriction follows from `floor(keys / 4) <= 512`. Query length and key count are different dimensions. The upper boundary includes the three trailing tokens after the last complete block. A transition may be split by the host runtime. The candidate never replaces sparse attention.

## Run on a trusted Mac

First follow [the runtime and model prerequisites](../README.md#run-the-model-locally). The first command checks the installed indexer with synthetic shapes. The second records verifier and cache comparisons on real model calls. The last two commands measure end-to-end performance with probing disabled.

```sh
mkdir -p runs
"$HOME/.omlx/bin/omlx-cluster-python" qsa_mask.py
python3 -B benchmark.py --allow-model-code --suite proof > runs/proof.jsonl
python3 -B benchmark.py --allow-model-code --suite audit --variants am > runs/audit.jsonl
python3 -B compare.py runs/audit.jsonl --audit --candidate m
```

## Interpretation

- The mask test covers 3- and 4-row calls, odd lengths, SIMD and threadgroup boundaries, and the last dense prefix.
- During the instrumented run, the original verifier and the candidate receive separate copies of the same cache. Selected full-width cycles compare logits, hidden states, exposed cache state tensors and offsets. Timing from the instrumented run is excluded. The probe does not compare every possible cache implementation or exercise every branch of cancellation and rollback.
- The audit uses a fixed-depth baseline and the candidate in two warmed workers across four deterministic suites. The 16 fixed-length pairs and six natural completions require activation. Very short answers or longer prompts in the scored suite can use the fallback. All three long-input pairs must use the original path, so their timing difference is a control for measurement variation.
- A speed conclusion requires a gain on the actual end-to-end workload and a repeat. Equality on a finite sample cannot establish quality for arbitrary use. Do not deploy an experimental patch based solely on this lab.
