# Contributing to respwn

Thanks for helping. respwn is an early research project, so issues describing how it did on
your repo (good or bad) are as useful as code.

## Development setup

```sh
uv venv && uv pip install -e '.[dev]'
pytest
```

Tests build tiny git repos in temporary folders; they need `git` on your path and no network.

## Ground rules

- **No future leakage.** Every feature must be computed through `RepoSnapshot` pinned to the
  commit being scored. A feature that peeks at later commits makes results look better than they
  are.
- **Measure before changing the default.** Changes to features, labels or models should report
  out-of-time PR-AUC against confirmed regressions (see `docs/`) before and after.
- **Benchmarks are read-only.** Benchmark projects (Django, QEMU, flask, pandas) are only ever
  read from local clones. Never open issues, PRs or comments on those projects about respwn
  results, and keep the isolation checks in `respwn_eval/safety.py` intact.
- **No secrets or pickles in the repo.** API keys come from the environment only. Shipped models
  are JSON (`respwn/modelfile.py`).

## Commit messages

We follow our own advice in [docs/adopting.md](docs/adopting.md): describe what changed and why,
and when you fix a regression add `Fixes: <sha> ("subject")` naming the change that caused it.

## License

By contributing you agree that your contributions are licensed under the Apache License 2.0.
