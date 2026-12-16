# Follow-up on Apple M3 Ultra

The same MLX Qwen4 checkpoint, oMLX 0.8.5, macOS 26.5.2 and a 512 GiB M3 Ultra were used throughout. The scheduler and tile experiments changed different parts of inference. Their results cannot be added.

## Eight scheduling policies

In one pass through the queue, each trial compared one candidate against fixed depth 3 on the same eight synthetic prompts, replayed in reverse arm order. Each trial loaded its own two warmed workers. The queue paused on GPU activity after the sixth policy and resumed from the next untested policy. Other applications were running, and these measurements do not establish isolated-hardware performance.

| Policy | Matched | Median decode change | Faster | Wall seconds, total | p90 seconds |
|---|---:|---:|---:|---:|---:|
| short-memory | 16/16 | +2.66% | 13/16 | 26.82 → 26.01 | 2.16 → 2.01 |
| less-switching | 16/16 | +2.05% | 9/16 | 26.69 → 25.84 | 2.14 → 1.99 |
| responsive | 16/16 | +1.58% | 11/16 | 26.69 → 25.86 | 2.13 → 2.00 |
| fast-start | 16/16 | +0.89% | 9/16 | 26.69 → 25.91 | 2.16 → 1.97 |
| long-memory | 16/16 | +0.78% | 11/16 | 27.68 → 27.21 | 2.26 → 2.26 |
| balanced | 16/16 | +0.51% | 10/16 | 26.21 → 25.47 | 2.11 → 1.94 |
| prefer-deep | 16/16 | +0.36% | 10/16 | 27.81 → 27.36 | 2.23 → 2.14 |
| prefer-shallow | 16/16 | -0.45% | 8/16 | 28.21 → 27.87 | 2.28 → 2.16 |

No policy met the 3% speed threshold. Short-memory had the highest median increase at 2.657%. Picking a maximum from eight trials introduces selection bias. [First-pass summaries](../evidence/first-screen.json) retain the counters used to verify the decision, without machine identifiers. Raw paired rows were not retained by the scheduler.

## Quantized projection tiles

The [Metal tile experiment](metal-tile.md) changed launch geometry only in eligible attention calls. This used a separate two-worker audit on the same engine at depth 3. Four groups shared the warmed workers, with prefix caching disabled. The speed run had no replay instrumentation. Both workers logged ordinary inference statistics, and candidate requests also recorded an activation marker.

| Group | Matched | Candidate requests using tile | Median decode change | Faster | Wall seconds, total | Scored |
|---|---:|---:|---:|---:|---:|---:|
| held | 16/16 | 16/16 | -0.01% | 8/16 | 26.62 → 26.63 | — |
| quality | 30/30 | 24/30 | -0.48% | 13/30 | 10.83 → 10.85 | 23 → 23 |
| complete | 6/6 | 6/6 | -0.31% | 2/6 | 21.19 → 21.31 | — |
| context | 3/3 | 0/3 | -0.42% | 0/3 | 16.77 → 16.79 | 3 → 3 |

Time goes from baseline to candidate. Long-context calls did not use the tile, so their difference is a control for measurement drift. Do not generalize this single series or count the control as a gain. [Recompute from the per-request records](../evidence/metal-tile.ndjson).

## Verifier parity

Replaying a forward with independent cache copies compared 104 arrays per sampled cycle, including logits, hidden states and exposed cache state. Offsets and structure were checked as well. The 1,994-token input crossed the 2,052-key limit during generation. There was no latency measurement inside this test.

| Prompt tokens | Probes | New tile | Original path | Equal arrays |
|---|---:|---:|---:|---:|
| 69 | 12 | 12 | 0 | 1,248 |
| 1,994 | 7 | 2 | 5 | 728 |
| 10,607 | 6 | 0 | 6 | 624 |

All recorded comparisons passed. [Probe records](../evidence/metal-tile-proof.json) document which path executed. The independent boolean-mask prototype also matched 114,228 elements across 55 synthetic shapes against the unpatched MLX VLM implementation. The running oMLX path already bypasses this mask.

## Recompute offline

```sh
python3 -B compare.py evidence/metal-tile.ndjson --audit --candidate m
python3 -B -m unittest discover -s tests -v
```

No checkpoint changes, production patches or claims about sampled-answer quality follow from these results.
