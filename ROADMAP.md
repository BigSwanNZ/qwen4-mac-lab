# Research plan

**Primary outcome** · Reduce time to a completed, correct answer for one local user. Keep checkpoint, prompt, thinking policy, sampler and target verifier fixed within a comparison. Track first-token time, decode rate and total time separately.

| Stage | Experiment | Exit condition |
|---|---|---|
| [v0.1](docs/results.md) | Isolated workers, paired comparisons, replay profiler, negative controls | Publish runnable code and an independently recomputable result, including losses. |
| [v0.2](https://github.com/BigSwanNZ/qwen4-mac-lab/milestone/1) | [Eight draft policies](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/1) and [runtime crossover](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/2) | Pass all screening gates below. Attribute runtime gains and policy gains separately. |
| [v0.3](https://github.com/BigSwanNZ/qwen4-mac-lab/milestone/2) | [MoE dispatch](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/3) and [sparse attention](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/4) | Validate exact routing, hidden states, logits, cache positions and rollback. Repeat timing with instrumentation disabled. |
| [v0.4](https://github.com/BigSwanNZ/qwen4-mac-lab/milestone/3) | [Independent reproduction](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/5) | Freeze candidates, test unseen tasks, repeat sampling, inspect answer quality blind and reproduce on another Mac. |

## Current evidence and next experiments

[Eight policies and attention tiles](docs/follow-up.md) failed screening. [The next cycle](docs/second-cycle.md) measured the isolated engine effect, three alternative proposal heads, a compiled routed MoE, prefix reuse and two reference policies. The general-purpose baseline remains fixed depth 3. A matched code batch is useful for further work. It cannot establish a general single-request gain.

[Cold prefill](docs/cold-prefill.md) rejected doubling the scheduling step. Despite 6/6 matching retrieval pairs, total time fell only 0.97% and intermediate QSA digests disagreed on both runs. Divergence was visible in the second GDN before the first sparse attention call. Avoid repeating the wider-step or 128×32 attention-tile screen.

[Online reference cutoff](docs/reference-control.md) failed on the fresh mixed tasks. All 24 timed pairs matched, with +0.13% median decode and 2.07% less wall time. The numeric tables still cost 6.87% more. Retire this cutoff and avoid further tuning on these tasks. A separate 60,960-layer-call route trace found 32.33% repeated packed expert weights across four verifier rows on the seeds, before any reference reads.

1. **Next experiment · routed MoE.** On stock 0.8.5 and fixed depth 3, replay real four-row windows from the target verifier on disposable workers. Measure a GPU-only mapping from the 32 routed selections per layer to unique experts and original row/slot positions. Compare a fused weight-reuse prototype with the installed fused kernel, including grouping costs. Preserve expert order, per-row arithmetic, scales and the final reduction. Require exact expert outputs before copied-cache comparisons of logits, hidden states, offsets and rollback. Treat the logical reuse fraction as a bound on repeated operands only. Drop this direction if mapping and kernel overhead consume the savings. Time any survivor without tracing against the installed baseline.
2. **Verifier and prefill.** Keep the stock outer step and arithmetic order. Measure the GDN recurrence and expert dispatch before changing layer boundaries again. The sparse main dispatch dominated the three recorded native operations in the first attention layer. Keep its selected-block order, distinguish cache reads from scoring, and recheck digests, cache offsets and rollback before any promotion.
3. **Confirmation.** Freeze the candidate before each of two fresh multi-domain rounds. Require at least 25% median paired single-stream decode gain and 15% lower total time on natural completions in each round. Retain matched greedy messages and lengths, zero new scored errors, retrieval integrity and unmodified thinking budgets. Check sampling quality separately with repeated draws and blind review. Publish per-task regressions. Reproduce independently and test installation and rollback before recommending any service change.

The earlier 3% cutoff is only a low-cost screening threshold. Skip busy machines and preserve all negative results. Use the resource-guarded entry point and run independent hardware jobs serially.

## Legacy scheduler screen

1. Compare each of eight policies with fixed depth 3 on eight prompts in forward and reverse order. Require identical normalized outputs, a median paired generation gain of at least 3%, at least 10/16 wins and no more than 5% extra p90 wall time.
2. Test survivors on 30 scored short tasks, 6 naturally terminated answers and 3 long retrieval trials. Require parity, zero new task errors, 3/3 retrieval passes, and at most 2% extra total time and 5% extra p90 time in each suite.
3. Repeat the original speed screen. Mark survivors for human review. Rotate the starting order each new round and keep results even when a candidate loses.
4. Invalid evidence or a failed worker leaves the same job pending. Resource skips leave the queue intact. New kernels, engine upgrades, quality review and deployment require separate work.

The automated screen is a search heuristic. Ten wins in sixteen comparisons do not establish significance. Repeated prompts are correlated, and searching many policies invites selection bias. Before making a recommendation, hold out fresh prompts and machines, group uncertainty estimates by prompt, and include all attempted configurations.

## Deliberate exclusions

No reductions in model precision, truncating reasoning, changing sampling distributions or disabling the target verifier to improve a headline number. The standalone lossy cache experiment remains a research control. There is no unattended installation into an existing model service and no automatic publication of local results.
