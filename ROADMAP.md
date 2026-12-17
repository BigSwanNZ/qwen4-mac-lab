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

[Four-row routed weight reuse](docs/expert-reuse.md) reached a 2.61% latency reduction on independent MoE calls using native buffer bindings. All 67 paired request outputs matched. Median generation was 0.96% slower on the fresh set and natural answers took 2.40% longer. Retire the paired kernel on this setup. Isolated gate/up timing even reversed sign when the router was included.

[Dependent cycles and rollback](docs/dependent-cycles.md) measured 4,950 deferred GDN reconstructions. Eager history saved at most 0.094 ms on the observed head-window mixes. Stop this path. Even feeding the same precomputed proposals increased paired median generation rate by only 20.68% across 16 pairs and saved 13.26% on one natural-stop task. This diagnostic cannot serve new inputs. With drafts synchronized at entry, verification still took 12.15–15.09 ms. Address target cost and useful tokens per call together.

1. **Next experiment · sparse target cost.** Trace the actual QSA implementation used for singleton verification at roughly 2k, 10k, 32k and 64k input tokens, distinguishing four-row head windows, context copies and single-token boundaries. Measure index scoring, top-k and sparse KV reads separately on copied inputs and as marginal changes to complete dependent forwards. Use the original 4,096-row prefill steps and measure cold first-token cost separately. Require identical selected block IDs, arithmetic order, cache positions, rollback and continuation. Avoid revisiting the rejected attention tiles. If sparse reads dominate, measure block overlap across adjacent query rows and test sharing loads without changing per-row reductions.
2. **More verified tokens per target call.** Use fresh synthetic complete answers with and without thinking. Measure the conditional rank of a rejected token in the draft distribution and the joint coverage of alternative short continuations. Compare the useful progress from an extra branch with the measured cost of all additional verifier rows, including head work, state reconstruction and cache isolation. Exclude pilot capture time only for clearly labeled diagnostics. Test an online candidate only if the measured budget can support the project targets. Keep target verification and the sampled path intact.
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
