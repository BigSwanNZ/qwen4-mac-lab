# Research plan

**Primary outcome** · Reduce time to a completed, correct answer for one local user. Keep checkpoint, prompt, thinking policy, sampler and target verifier fixed within a comparison. Track first-token time, decode rate and total time separately.

| Stage | Experiment | Exit condition |
|---|---|---|
| [v0.1](docs/results.md) | Isolated workers, paired comparisons, replay profiler, negative controls | Publish runnable code and an independently recomputable result, including losses. |
| [v0.2](https://github.com/BigSwanNZ/qwen4-mac-lab/milestone/1) | [Eight draft policies](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/1) and [runtime crossover](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/2) | Pass all screening gates below. Attribute runtime gains and policy gains separately. |
| [v0.3](https://github.com/BigSwanNZ/qwen4-mac-lab/milestone/2) | [MoE dispatch](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/3) and [sparse attention](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/4) | Validate exact routing, hidden states, logits, cache positions and rollback. Repeat timing with instrumentation disabled. |
| [v0.4](https://github.com/BigSwanNZ/qwen4-mac-lab/milestone/3) | [Independent reproduction](https://github.com/BigSwanNZ/qwen4-mac-lab/issues/5) | Freeze candidates, test unseen tasks, repeat sampling, inspect answer quality blind and reproduce on another Mac. |

## Current evidence

[Eight-policy screening and the projection-tile audit](docs/follow-up.md) left the fixed depth 3 configuration in place. No policy cleared the first gate. Changing the tile width alone did not speed up complete answers. The next controlled comparisons are the engine-version crossover and MoE dispatch. Keep the mask prototype separate because the deployed compatibility implementation already skips that operation for short prefixes.

## Automated decision process

1. Compare each of eight policies with fixed depth 3 on eight prompts in forward and reverse order. Require identical normalized outputs, a median paired generation gain of at least 3%, at least 10/16 wins and no more than 5% extra p90 wall time.
2. Test survivors on 30 scored short tasks, 6 naturally terminated answers and 3 long retrieval trials. Require parity, zero new task errors, 3/3 retrieval passes, and at most 2% extra total time and 5% extra p90 time in each suite.
3. Repeat the original speed screen. Mark survivors for human review. Rotate the starting order each new round and keep results even when a candidate loses.
4. Invalid evidence or a failed worker leaves the same job pending. Resource skips leave the queue intact. New kernels, engine upgrades, quality review and deployment require separate work.

The automated screen is a search heuristic. Ten wins in sixteen comparisons do not establish significance. Repeated prompts are correlated, and searching many policies invites selection bias. Before making a recommendation, hold out fresh prompts and machines, group uncertainty estimates by prompt, and include all attempted configurations.

## Deliberate exclusions

No reductions in model precision, truncating reasoning, changing sampling distributions or disabling the target verifier to improve a headline number. The standalone lossy cache experiment remains a research control. There is no unattended installation into an existing model service and no automatic publication of local results.
