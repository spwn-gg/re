# Any repo: general model, then per-repo

Mark's decision (2026-12-12): a new repo is scored by a **general model** pooled over the
benchmark repos, and switches to a **per-repo history model** once it has enough labels of its own.

```sh
respwn-eval --repo path/to/repo clone                                   # local clone, push disabled
respwn-eval --repo path/to/repo --db data/x.sqlite onboard --out data/x.pkl
respwn score --repo path/to/repo --model data/x.pkl HEAD
```

`onboard` does everything in one pass:

1. **Detect** (`respwn_eval/profile.py`). History mode: if more than 30% of mainline commits
   are merges, each non-merge patch is a change (QEMU style); otherwise each mainline commit
   (Django style). Label source: "explicit" if the last 3 years hold at least 100 fix messages
   naming the culprit ("Regression in <sha>", "Fixes: <sha>", ...); otherwise SZZ (git blame on
   the lines each bug fix changed).
2. **Label and extract** history features (project-neutral: test and docs paths and fix words
   are generic, nothing Django-specific).
3. **Switch**: 50+ risky labelled commits -> per-repo history model; fewer -> the general model.
   The Groundhog stack stays the general one either way.

Detected: Django first-parent/explicit, QEMU no-merges/explicit, flask no-merges/SZZ.

## Results

Cross-repo, history only, test 2021-2025:

| target | trained on the other repo | trained on its own history |
|---|---|---|
| Django | PR-AUC 0.141 | 0.184 |
| QEMU | 0.084 | 0.106 |

**When to switch** (QEMU, repo-only model trained on its N most recent risky labels before 2020):
25 risky -> 0.083 (general 0.084), 50 -> 0.097, 100 -> 0.096, 400 -> 0.100. Repo-only wins from
about 50 risky labels, hence `MIN_RISKY = 50`.

**Cold start with Groundhog** (history model and stack both trained on the other repo, test 2023-2025):
Django 0.264 vs Groundhog alone 0.233; QEMU 0.147 vs 0.146. Calibration holds (mean predicted 4.5% vs
3.9% actual on Django, 3.3% vs 3.7% on QEMU).

**Unseen repos** (general model never saw them; labels are SZZ, so noisier):
see `scripts/third_repo_eval.py`.

| repo | commits / risky | random | diff size | general | per-repo |
|---|---|---|---|---|---|
| flask | 810 / 25 | 0.033 | 0.166 | 0.186 (ROC 0.871) | 0.239 (ROC 0.886) |

The general model ranks well on flask but under-predicts its rate (1.3% mean vs 3.1%), because
SZZ labels are denser than explicit ones. Ranking and buckets on a fresh repo are therefore
conservative until per-repo retraining kicks in.

Scripts: `scripts/general_model_eval.py`, `scripts/third_repo_eval.py`.
