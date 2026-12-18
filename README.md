# Qwen4 Mac Lab

[![Offline checks](https://github.com/BigSwanNZ/qwen4-mac-lab/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/BigSwanNZ/qwen4-mac-lab/actions/workflows/checks.yml)

[中文说明](README.zh-CN.md) · [Cold prefill](docs/cold-prefill.md) · [Reference drafts](docs/second-cycle.md) · [Scheduling and tiles](docs/follow-up.md) · [Release measurements](docs/results.md) · [Research plan](ROADMAP.md) · [Milestones](https://github.com/BigSwanNZ/qwen4-mac-lab/milestones)

A local inference lab for Qwen4 on Apple silicon. It measures speculative decoding, replays the target verifier to locate costs and checks returned messages before accepting a speed claim.

**[Shorter drafts and cold prefill](docs/width-cost.md)** · Across 854 paired starts, waiting for proposal scores lowered estimated median generation by 3.71% relative to the combined worker. Even free scores yielded no median gain. Splitting sorted Q6 expert rows preserved outputs and lost at all eight full sites. Keeping the two GDN control projections intact allowed 2,048-row tiles. Four cold retrieval pairs saved 0.88% median wall time and 2.47% in aggregate. One pair dominated the saving. Keep it experimental.

**[Routed reads and shared expert timing](docs/expert-reads.md)** · On six new tasks in both orders, the dynamic draft and paired mixer control gained 10.33% median generation and saved 7.19% of wall time after warmup. Moving the shared expert beside top-k changed generation by −0.07% relative to that control. Retire this scheduling change. Replaying the packed reads without the routed dots left just 0.35 ms between checked reads and full computation.

**[GPU-selected draft vocabulary](docs/launch-and-drafts.md)** · Scoring a quarter of the Q8 draft rows raised median paired decode by 7.92%. With the paired mixer it rose **10.81%** over stock across 12 fresh greedy pairs. Mixed wall time fell 6.13%, code and prose time fell 8.50% and six previously seen complete answers took 10.15% less time. All 51 deterministic and 12 sampled pairs matched. Sampling bypassed both kernels. First use hurt short requests and long inputs still wait on prefill. Continue testing in isolation.

**[Verifier dispatch and cooperative Metal kernels](docs/dispatch.md)** · Two-row Q8 mixers saved 0.392 ms in dependent replay. On six fresh prompts run in both orders, all 12 greedy responses matched, median paired decode rose 2.61% and total time fell 1.59%. The first short prompt was slower. All 32 matched-seed sampling pairs bypassed the kernel and agreed. Keep the installed path.

**[Cold projections and deeper drafts](docs/bulk-and-depth.md)** · Across 402 starts after full accepts, three more drafts added 9.92 ms per paired chain. Even perfect hindsight produced an estimated 5.10% median local gain. The prefill probe found most of the expert and recurrent block time in projections. Keep the original kernels and depth three.

**[Joint cycle and new Metal kernels](docs/joint-cost.md)** · Sharing Q8 hyper-connection weights across two rows improved median paired decode by 1.07% and cut total time by 0.80%. All 12 deterministic pairs matched. The first short request slowed down. At 35,598 input tokens, experts and gated delta networks together accounted for about 59% of synchronized cold prefill. Keep the installed path.

**[Second draft and expert costs](docs/branch-budget.md)** · Of 902 alternative continuations, 87 added progress. Free alternatives would raise median local progress by 1.09% at the same starting positions. Replaying exact precomputed gate/up results saved 2.57 ms per target call, below the estimated 3.36 ms needed. These are diagnostics. Keep fixed depth 3.

**[Grouped sparse verification](docs/sparse-verification.md)** · Grouping Metal launches preserved all 52 deterministic pairs. Across the 12 pairs that exercised sparse attention in the dedicated trial, median paired generation speed rose 1.20% while total time increased 0.37%. First use lost 8.40% and the repeat gained 3.07%. Keep the stock path.

**[Draft and rollback costs](docs/dependent-cycles.md)** · A diagnostic that precomputed the same proposals increased median paired generation rate by 20.68% in 16 pairs. The only natural-stop task took 13.26% less time. This requires a prior run of the same input. Eager recurrent state recording also failed to justify integration.

**[Metal expert reuse](docs/expert-reuse.md)** · Sharing Q6 weights between verification rows reduced isolated routed-block latency by 2.61%. The integrated worker matched 67/67 deterministic pairs but generated 0.96% more slowly on six new tasks run twice. Total time on six natural completions increased 2.40%. Keep stock verification.

**[Reference cutoff](docs/reference-control.md)** · On 24 timed requests using the installed engine, the cutoff changed median paired generation speed by +0.13% and reduced total time by 2.07%. Every output pair matched. Related code was faster, changing tables slower. Keep fixed depth 3.

**Cold prefill** · An 8,192-token step saved 0.97% of total request time and changed internal attention outputs despite six matching answer pairs. The first observed divergence occurred in the second gated delta network. Keep the 4,096-token baseline. [Reproduce the traces and integrity checks](docs/cold-prefill.md).

**Reference drafts** · In two new synthetic code series the RC plus reference proposals improved median paired decode by 17.92% over the installed control and reduced total request time from 33.47 to 29.07 s. Against the same RC without references the improvements were 11.41% and 8.37%. All eight normalized responses matched. Changing numeric tables regressed. [Run a private batch or inspect every comparison](docs/second-cycle.md).

**Follow-up** · None of eight scheduling policies cleared the initial 3% speed gate. All 128 pairs matched. Retiling quantized attention projections changed fixed-budget decode speed by −0.014% across 16 further pairs. See [the follow-up](docs/follow-up.md) for the natural completions and controls.

**First result** · Keep fixed MTP depth 3 on the tested setup. The experimental controller matched 71/71 paired greedy outputs across five groups, including repeats. Its median decode change on the same 16-pair screen went from **+0.94% to −3.85%** on a shared M3 Ultra. Both variants scored 23/30 on short tasks. [Inspect the measurements and limitations](docs/results.md).

## Verify without a Mac or a model

Use Python 3.11+ on macOS or Linux. The offline checks use the standard library.

```sh
git clone https://github.com/BigSwanNZ/qwen4-mac-lab.git
cd qwen4-mac-lab
python3 -B -m unittest discover -s tests -v
python3 -B verify_snapshot.py
python3 -B experiments.py
python3 -B reference_report.py
python3 -B reuse_report.py
python3 -B rollback_report.py
python3 -B joint_report.py
python3 -B bulk_report.py
python3 -B dispatch_report.py
python3 -B launch_report.py
python3 -B read_report.py
python3 -B width_report.py
python3 -B stream_report.py
python3 -B branch_report.py
python3 -B sparse_report.py
python3 -B prefill_report.py
python3 -B profile_report.py evidence/verifier-trace.ndjson
```

## Run the model locally

Tested with MLX 0.32.5, [oMLX](https://github.com/jundot/omlx) 0.8.5 and the MLX checkpoint `mlx-community/Qwen4-35B-A3B-oQ6e-mtp`. Provide your own trusted installation and weights. Each variant loads another model worker. Two can require over 100 GiB of available unified memory. Check available memory before running. Direct benchmark.py runs have no guard. Prefer [guarded_run.py](docs/second-cycle.md#recompute-or-reproduce) on a shared machine.

The default runtime is `~/.omlx/bin/omlx-cluster-python`. The default model directory is `~/.omlx/models/mlx-community/Qwen4-35B-A3B-oQ6e-mtp`. Override these with `--python` and `--model-dir`. **Review local model code before passing `--allow-model-code`**. The tokenizer and renderer may execute Python. Temporary homes and offline flags do not provide a security sandbox.

```sh
mkdir -p runs
python3 -B benchmark.py --allow-model-code --suite smoke > runs/smoke.jsonl
python3 -B compare.py runs/smoke.jsonl

for suite in held quality complete context; do
  python3 -B benchmark.py --allow-model-code --variants au --policy fast-start --suite "$suite" > "runs/$suite.jsonl" || break
  python3 -B compare.py "runs/$suite.jsonl" || break
done
```

Workers bind temporarily to loopback with separate local configuration and no persistent prompt cache. The followup suite uses temporary caches for its cache variants. They share a read-only-by-convention link to the chosen model directory. Requests use synthetic inputs except for explicit local batches, which print the answer text. JSONL records include performance measurements and digests, omitting message text. The checker removes randomly generated tool call IDs before hashing the full message. It also checks stop reasons, generated lengths and scored outcomes. A zero exit indicates observed parity on that suite. Speed acceptance is separate. Exit 1 indicates divergence and exit 2 indicates invalid evidence.

| Variant | Worker configuration |
|---|---|
| `a`, `b`, `c` | oMLX 0.8.5, fixed MTP depths 3, 2, 1 |
| `5`, `6`, `7`, `8`, `9` | [Draft width and cold prefill diagnostics](docs/width-cost.md) on 0.8.5 |
| `d` | oMLX 0.8.5, built-in adaptive depth up to 3 |
| `S`, `V` | [Sparse verifier replay and grouped Metal trial](docs/sparse-verification.md) on 0.8.5 |
| `D`, `L`, `U` | [Synthetic diagnostics](docs/dependent-cycles.md) for GDN rollback, cycle latency and precomputed proposals on 0.8.5 |
| `p`, `P` | Isolated expert replay and [experimental paired Q6 verifier](docs/expert-reuse.md) on 0.8.5 |
| `m` | oMLX 0.8.5, depth 3, [experimental Metal projection tiles](docs/metal-tile.md) |
| `u` | oMLX 0.8.5 with an experimental request-local depth policy |
| `e`, `f`, `i` | Optional oMLX 0.8.6rc2, depth 3, depth 2, or policy |

The optional RC comparison uses a SHA-256-pinned CPython 3.11 wheel from the official release. Supply `--wheel PATH` or explicitly enable `--download-rc`. For a runtime-only comparison use `--variants ae` and `compare.py INPUT --candidate e`. For the policy effect on RC2 use `ei` and `--baseline e --candidate i`. A four-worker crossover requires correspondingly more free memory.

## Investigate costs

```sh
python3 -B benchmark.py --allow-model-code --suite profile > runs/trace.jsonl
python3 -B profile_report.py runs/trace.jsonl
```

The profiler synchronizes MLX work and replays selected verifier cycles on copies of the cache. Replayed outputs are confined to measurement. Timing a modified graph estimates marginal cost. Validate candidate improvements again with profiling disabled.

The legacy [local queue](docs/nightly.md) explores eight policies, retains failures and sends survivors through independent suites. It never edits the running service. The controller changes draft depth only. The engine continues to sample, verify and commit tokens. Stochastic suites `daily` and `sample` are exploratory and are excluded from greedy comparisons.

### Standalone Metal experiment

```sh
"$HOME/.omlx/bin/omlx-cluster-python" research/metal_kv.py --sizes 1 129 4096 131072 --rounds 12
```

This is an independent, lossy 4-bit cache experiment on synthetic dense attention. It is disconnected from Qwen4 inference. The numerical codebook follows the [published rk4v4 reference](https://github.com/1314521gjy/engine-tuning-kit/blob/cc047e39b728a64bf34ce37511dff3eaa5186a4f/skills/rk4v4-kv-quantization/references/codebook.md). Compatibility with other implementations has not been established.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md). Original code and documentation are licensed under [Apache-2.0](LICENSE). Models, runtimes and third-party repositories retain their own terms. No weights, upstream implementations or private conversations are bundled. This project is independent of Qwen, Apple and oMLX.
