# Cold document prefill on the M3 Ultra

**Decision.** Keep the stock 4,096-token prefill schedule. Doubling the maximum step to 8,192 saved 0.82 seconds across 84.20 seconds of requests. The final answers agreed but the wider schedule changed intermediate attention outputs. Keep this variant confined to the benchmark.

## Paired cold retrieval

Single-stream oMLX 0.8.5 with MLX 0.32.5, fixed MTP depth 3, M3 Ultra with 512 GiB and the same oQ6e checkpoint as the [previous cycle](second-cycle.md). Two separately warmed workers used identical greedy settings and no prefix cache. The synthetic document grew by appending rows. Each question followed the document and asked for three exact records. The workers ran serially in both orders per length. All 12 responses returned 80 tokens, stopped naturally and reproduced the requested lines. All six pairs matched on normalized message hash. No weights, sampler, verification logic or engine version changed.

| Input tokens | Model prefill steps, stock → wide | Mean first token (s) | Two requests (s) | Time saved | Paired decode change |
|---:|---:|---:|---:|---:|---:|
| 10,596 | 3 → 2 | 3.880 → 3.820 | 8.448 → 8.342 | 1.25% | −1.10% |
| 32,466 | 8 → 4 | 12.165 → 11.925 | 25.107 → 24.630 | 1.90% | −0.38% |
| 64,866 | 16 → 8 | 24.860 → 24.470 | 50.644 → 50.407 | 0.47% | −28.09% |

The largest group includes a wide-step reply at 80.69 tok/s, followed by 177.13 tok/s on repeat. Both used 16 MTP cycles. With short generated tails and only two pairs per length, the cause of that variation is unresolved. The overall median paired decode change was −1.34%. Timed requests retained only step-length markers. The separate synchronized trace, hash capture and cache checks below are excluded from all performance claims.

## What the native sparse path spends time on

The first sparse attention layer was instrumented during prefill. Each operation was materialized separately after evaluating its inputs. Times sum over all sparse query windows of that layer.

| Input tokens | Index scores (ms) | Block selection (ms) | Selected K/V reads and attention (ms) |
|---:|---:|---:|---:|
| 10,596 | 2.545 | 1.460 | 49.365 |
| 32,466 | 18.406 | 6.042 | 190.038 |
| 64,866 | 70.654 | 20.234 | 413.127 |

The native kernel reads selected blocks directly. No separate gather time can be extracted from that call. At 64,866 tokens this dispatch accounted for about 82% of the three recorded operations. This fraction applies only to those operations in one layer. Projections, recurrence, experts, cache preparation, dense prefix and other layers are outside this measurement. After the cached key count exceeded 32,768, 4,096-row submissions split into two sparse query windows of at most 2,048 rows.

Six captured windows at offsets 4,096 and 8,192 were each replayed in shuffled order with one warm-up and four measured repeats per geometry. The stock 64×64 tile matched 24/24 times. A 128×32 tile changed the attention array on all 24 measured calls. A 64×32 tile returned no usable measurement on this build. No replay output was returned to the model.

## Internal checks

The 32,466-token integrity run hashed each sparse layer's contiguous 16-bit output rows in order, including the MTP attention head. Prefix digests were compared only at matching cumulative offsets, so different chunk boundaries alone cannot change the digest. The head trails the ten backbone layers by one token. At offset 16,384, each backbone cache was copied, trimmed by three tokens, restored from the original tail and compared across K, V, raw index keys and positions. Both schedules passed these 20 rollback checks per run. They failed the internal agreement check at all 44 shared layer boundaries despite matching retrieval.

On a fresh pair of workers we repeated the proof while additionally comparing each 4,096-row region of the first 8,192 tokens. All 88 stock prefix hashes and 44 wide prefix hashes reproduced within their respective schedules. Both schedules agreed at the input and output of the first gated delta network (GDN) and the following expert block. The second GDN received identical inputs but emitted different rows in both regions. The first sparse attention layer already received different inputs. The first observed difference therefore occurs upstream of sparse attention. This narrows the investigation to the second GDN call or its state. Hashes cannot establish a particular arithmetic cause or the magnitude of the drift.

This is a rejection screen. Correct retrieval on synthetic records gives no guarantee for other tasks. The candidate failed before broader sampling or new-domain evaluation. Existing general-purpose and sampled measurements remain specific to their tested configurations.

## Reproduce

Use a trusted checkout, model and [local runtime](../README.md#run-the-model-locally). The schedule experiment requires a stock 4,096 floor, the native sparse path and at least 128 GiB system memory. The shared launcher still checks available memory, CPU, disk and available GPU counters. A busy host returns 75. Use a private output directory.

```sh
set -e
state="$HOME/Library/Application Support/Qwen4MacLab/evidence"
mkdir -p runs
run_prefill() {
  python3 -B guarded_run.py --state-dir "$state" -- --allow-model-code "$@"
}
run_prefill --suite prefill > runs/prefill-trace.ndjson
run_prefill --suite coldproof > runs/prefill-proof.ndjson
run_prefill --suite cold > runs/prefill-cold.ndjson
run_prefill --suite coldproof --boundary > runs/prefill-repeat.ndjson
python3 -B prefill_report.py --folder runs
```

The standard-library report defaults to the published records in [evidence](../evidence). Use `python3 -B prefill_report.py --require-exact` for the strict gate. The committed negative control returns 1. The per-suite comparator checks response parity for `cold` and additionally checks cumulative layer hashes for `coldproof`. Do not promote a candidate based only on the timing suite.
