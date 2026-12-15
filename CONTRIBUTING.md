# Contributing

Please start with a reproducible observation and a small test. See [the research plan](ROADMAP.md) for open problems.

- Run `python3 -B -m unittest discover -s tests -v` and `python3 -B verify_snapshot.py` with Python 3.11 or later.
- Include the hardware family, OS and runtime versions, exact experiment arguments, pair counts, first-token and wall times, output parity and any failures. Separate exploratory profiles from ordinary inference timings.
- For a kernel change, cover shape boundaries, rejected draft paths and cache rollback. Show results from the original target verifier before measuring speed.
- Use synthetic inputs. Never attach model shards, private prompts, service logs, configuration files, access tokens or machine-specific paths. Review diffs and metadata before publishing.
- A local benchmark can execute model Python code. Review all dependencies and changes in an isolated checkout. Keep untrusted pull requests off machines that hold local models or credentials.

Contributions are under Apache-2.0. Please retain attribution and keep model and third-party licensing terms separate.
