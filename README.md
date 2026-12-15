# Qwen4 Mac Lab

A reproducible lab for faster single-request Qwen4 inference on Apple silicon. It compares speculative decoding strategies on the same checkpoint and checks the returned messages before reporting a speed win.

**Status** · Research software for trusted, local experiments. No model weights, chat histories or server configuration files are distributed. No production server patch is installed.

## What is being tested

- A request-local controller chooses one to three draft tokens from recent acceptance rates and measured cycle costs. The engine owns sampling, verification and cache commits.
- Paired trials measure generation rate, time to first token and wall time. Deterministic comparisons check normalized message digests, completion lengths, stop reasons and task-specific assertions.
- A separate profiler measures verifier costs with fresh cache copies. A lossy Metal cache experiment is isolated from every model-serving path.

## Scope

The initial target is the MLX checkpoint `Qwen4-35B-A3B-oQ6e-mtp` and [oMLX](https://github.com/jundot/omlx) 0.8.5. This project is independent of Qwen, oMLX and Apple. Prompts and test fixtures are synthetic.

## License

Original source and documentation are licensed under [Apache License 2.0](LICENSE). External runtimes and models retain their respective terms.
