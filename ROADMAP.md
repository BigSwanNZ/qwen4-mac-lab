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

[Sparse verification](docs/sparse-verification.md) found row-exact masked attention across 7,050 sparse layer-rows. Sharing adjacent loads lost to grouped launches on dependent forwards. The latter matched 52/52 deterministic pairs but showed only +1.20% paired median generation and 0.37% more total time across 12 active pairs. The first pass lost 8.40%, the repeat gained 3.07%. Retire both variants here. Long retrieval is dominated by cold prefill. Keep first-use costs visible.

[Alternative proposals and target cost](docs/branch-budget.md) ruled out an unconditional second root draft. Only 87/902 alternatives added progress. Even at zero cost the median local increase at fixed starts was 1.09%. Precomputing all 40 gate/up outputs saved 2.57 ms on dependent target calls, versus about 3.36 ms needed per non-copy window. The whole feed-forward block saved 4.47 ms. No precomputed result can serve new inputs. Preserve the baseline.

[Joint cost and shared hyper-connection weights](docs/joint-cost.md) measured a real dependent draft between two target calls. Even free vocabulary projections saved only 2.565 ms. The two-row Q8 Metal up projection saved 0.202 ms and reached +1.07% median decode and 0.80% less wall time on 12 matching fresh pairs. Splitting the down projection lost time. Retire these variants. On a separate cold 35,598-token retrieval, first token took 13.40 of 13.82 seconds. In the synchronized full-model trace, experts took 31.85% and gated delta networks 27.02%.

[Large projections and conditional depth](docs/bulk-and-depth.md) found that the Q6 gate/up and down projections cost 7.323 and 3.992 ms at 4,096 rows. GDN input and output projections cost 9.072 and 3.202 ms. Avoid the two-index gather, merged control projections and direct recurrence. Two runs reproduced 402 deeper-draft trials after actual full accepts. Advancing three extra proposals cost a median 9.922 ms with continuation. Even hindsight selection estimated only +5.10% median local rate at fixed starts. Retire this depth extension.

1. **Next experiment · measure the cost of submitting the whole verification graph.** Keep width four, all 40 target layers and the three genuine draft steps. Record loaded quantized bytes, scales and biases by projection on the trusted trajectories. Separate unique expert rows from repeated logical reads. Compare the resulting traffic estimates with an isolated device streaming measurement and matched dependent chains. Avoid interpreting logical reads as measured DRAM traffic. To determine whether host submission or device work limits progress, delay submission of the same graph until construction ends, compare with stock eager dispatch and measure fully built graph evaluation separately. Include both rollback and the next dependent call. Measure any host-only savings against the 3.36 ms budget and the gain in complete cycles.
2. **Build a candidate at the measured bottleneck.** If submission is material, cache a pure fixed-width group of target operations spanning both the residual mixer and projections, with explicit cache inputs and outputs. If device traffic dominates, measure shared packed reads across all four rows in the largest remaining projection family, including expert down and the full routing and reduction path. Use real activation and cache comparisons before ordinary timing. Preserve the stock sampled path and rollback for every accepted prefix. Avoid isolated MoE compilation, small tile sweeps, longer chains and retired policies. Keep cold prefill at 4,096 rows. For further prefill work focus on the Q6 sorted products and keep the two small GDN controls separate.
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
