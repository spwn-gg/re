# re
A tool to evaluate the risk of a change. re - risk evaluator.

Architecture and decisions: see the project's architecture doc. In short, a Python
core scores a commit through a `RepoSnapshot` pinned to that commit, so no feature
can see the future. The eval harness (`respwn_eval`) calls the same core.

## Milestone 1: local Django benchmark

Everything runs on a local clone. Nothing is ever pushed, posted or sent to the
Django project: the harness refuses to run if code host tokens are set or if the
clone has a working push URL, and the core's git runner only allows read commands.

```sh
uv venv && uv pip install -e '.[dev]'
respwn-eval --repo bench/django clone      # clone with push disabled
respwn-eval --repo bench/django labels     # gold labels, 1 year horizon
respwn-eval --repo bench/django extract    # diff-size features, cached in data/django.sqlite
respwn-eval --repo bench/django run        # random and diff-size baselines
pytest
```

**Labels.** A commit is risky if a later mainline commit names it as the cause of a
regression ("Regression in <sha>", "introduced by <sha>", "caused by <sha>") within
365 days. Commits younger than 365 days are not labelled.

**Metrics.** PR-AUC (primary, since the risky rate is about 2.5%), ROC-AUC, and recall
when reviewers look at the top 10% of commits by score. Reported overall, per year,
and for a recent slice (from 2025-06-01) meant to sit after LLM training cutoffs.
