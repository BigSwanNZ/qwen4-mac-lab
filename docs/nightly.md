# Legacy scheduler queue

All eight policies have been screened. For current experiments use the [research plan](../ROADMAP.md) and the [guarded trial launcher](second-cycle.md). Repeating this queue only reproduces the scheduler screen.

Use a trusted, pinned checkout. Run the controller from the same account as the local model once the model code and interpreter have been reviewed. Stop any duplicate local experiment first.

```sh
state="$HOME/Library/Application Support/Qwen4MacLab/evidence"
python3 -B sweep.py --state-dir "$state" --plan
python3 -B sweep.py --state-dir "$state" --allow-model-code
python3 -B sweep.py --state-dir "$state" --allow-model-code --steps 8 --night-batch
```

The second command executes one step. The third executes up to eight sequential steps. With `--night-batch`, only the first step may start outside 02:00–05:00 local time. No new step starts after a 30-minute batch budget, and a trial has a 15-minute timeout plus shutdown time. An exclusive lock prevents overlapping batches using the same directory.

Schedule the third command with a user LaunchAgent if desired. Use absolute paths to a trusted Python 3.11+ interpreter, the pinned script and the state directory. Set a daily calendar trigger during a quiet period. Keep external pull requests and unreviewed updates out of the scheduled copy. No service is installed when cloning this repository.

The queue writes a local `index.html` and `history.json`. Progress follows [the gates](../ROADMAP.md). It skips a batch below 12 GiB free scratch space, below 130 GiB estimated free plus inactive memory on macOS, above 85% of logical cores in one-minute load average, or at a median reported GPU load of at least 35% over three samples. GPU readings are best effort when the driver exposes counters. This preflight cannot prevent interference during a trial.

A fingerprint covers the launcher and selected checkpoint configuration, tokenizer and Python files. The worker independently checks its oMLX version, checkpoint index and shard presence. It does not hash every weight shard or runtime dependency. Review any changes before choosing a new state directory. A skip, crash or validation error leaves the pending job in place. The queue never pushes data, updates itself or deploys a policy.
