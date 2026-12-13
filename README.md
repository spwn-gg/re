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

**Labels.** A commit is risky if, within 365 days, a later mainline commit blames it:
"Regression in <sha>", or "introduced in/by <sha>" / "caused by <sha>" when the text
just before names a failure (crash, broken, bug, error, fail). Commits younger than
365 days are not labelled. `--mode strict|breakage|any` switches the wording rule.

**Metrics.** PR-AUC (primary, since the risky rate is about 2.5%), ROC-AUC, and recall
when reviewers look at the top 10% of commits by score. Reported overall, per year,
and for a recent slice (from 2025-06-01) meant to sit after LLM training cutoffs.

## Milestone 2: history model

```sh
respwn-eval --repo bench/django extract-history   # one mainline pass, ~25 s
respwn-eval --repo bench/django silver            # SZZ and revert links, ~1 min
respwn-eval --repo bench/django rolling           # logistic vs boosted, test years 2021-2025
respwn-eval --repo bench/django train             # final model -> data/model.pkl
respwn score --repo bench/django --model data/model.pkl HEAD
```

History features (file age, churn, authors, known regressions in the files, author
experience, change spread) come from `respwn.history.HistoryState`, which only sees
commits before the one being scored. The default model trains on the original labels
plus SZZ labels (git blame on lines each bug fix changed) and is recalibrated to the
original labels. Results: `docs/m2-history-model.md`.

## Milestone 3: LLM verdict (default score)

The default score stacks the history model with the verdict of a decision model
(`baseten/groundhog-1` through OpenRouter's Decisions API) and is calibrated to
confirmed regressions. It is cut into **high** (15%+), **medium** (5%+) and **low**.
If the LLM call fails or `--no-llm` is set, the history probability is used and no
code leaves the machine.

```sh
export OPENROUTER_API_KEY=...                       # never committed or stored
respwn-eval --repo bench/django train-hybrid         # needs cached LLM results for test commits
respwn score --repo bench/django --model data/hybrid.pkl --project django/django HEAD
```

Results, including Jev 1.14 for comparison: `docs/m3-decision-models.md`.

## Any repo

```sh
respwn-eval --repo path/to/repo --db data/x.sqlite onboard --out data/x.pkl
respwn score --repo path/to/repo --model data/x.pkl HEAD
```

`onboard` detects the repo's history style (squash vs merge-based) and label source
(explicit "Regression in / Fixes: <sha>" vs SZZ), builds labels and features, and uses the
general model (`train-general`, pooled over Django and QEMU) until the repo has 50+ risky
labels, then a per-repo history model. Details and results: `docs/any-repo.md`.

## Fast-track

`respwn score` also says whether a change is safe to fast-track: its score is below a per-repo cut-off
set so that at most 5% of risky changes are fast-tracked (aimed at 2.5% on past data to allow for drift).
Results: `docs/fast-track.md`.
