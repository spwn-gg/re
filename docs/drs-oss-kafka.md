# re vs DRS-OSS on Kafka (ApacheJIT)

DRS-OSS ([arXiv 2511.21964](https://arxiv.org/abs/2511.21964)) fine-tunes Llama 3.1 8B on ApacheJIT and
reports ROC-AUC 0.895 and F1 0.641. This runs re on one ApacheJIT project, Apache Kafka, using
ApacheJIT's labels and DRS-OSS's train, validation and test windows. Scripts:
`scripts/drs_oss_compare.py` and `scripts/drs_oss_pooled.py`. Everything ran on local clones only.

## Rebuilding DRS-OSS's split

The paper only says "80/10/10 chronological". Its code
([jit-dp-llm](https://github.com/Ali-Sayed-Salehi/jit-dp-llm)) pools all ApacheJIT projects, sorts them by
author date and cuts at 80% and 90%. The model its tool serves is `llama3.1_8B_apachejit_small`, trained on
ApacheJIT's train file plus `test_small`. On that data the test window starts on 2017-10-14 and is 16.2% risky.
Without `apache/hadoop` (969 test commits, all labelled clean) it is 19.8% risky. That matches the 19.2%
implied by DRS-OSS's own precision, recall and accuracy, so DRS-OSS most likely tested without hadoop.
The `total` setup (all 106k ApacheJIT commits, test window from 2018-12-14) is shown as a check.

## Results on Kafka

The test window is the last 10% of the pooled data. re is trained only on Kafka commits before the validation window.
The F1 threshold is the best-F1 cut on validation, as DRS-OSS does. The Groundhog stack is fitted on validation.

**DRS-OSS setup (ApacheJIT small):** 417 train commits (77% risky), 323 validation (66%), 268 test (27%).

| model | ROC-AUC | PR-AUC | F1 | precision | recall | top 5% | top 10% | top 30% |
|---|---|---|---|---|---|---|---|---|
| diff size | 0.784 | 0.599 | 0.476 | 0.319 | 0.932 | 0.151 | 0.288 | 0.603 |
| Kamei logistic (ApacheJIT's 12 metrics) | 0.798 | 0.597 | 0.477 | 0.321 | 0.932 | 0.137 | 0.233 | 0.630 |
| re history model | 0.782 | 0.567 | 0.509 | 0.351 | 0.932 | 0.137 | 0.233 | 0.603 |
| Groundhog verdict alone | 0.805 | 0.583 | 0.535 | 0.376 | 0.932 | 0.123 | 0.247 | 0.603 |
| **re history + Groundhog** | **0.811** | **0.618** | **0.543** | 0.388 | 0.904 | 0.151 | 0.288 | 0.630 |
| DRS-OSS (paper, 14 projects pooled) | 0.895 | n/a | 0.641 | 0.491 | 0.840 | 0.315 | 0.503 | 0.864 |

95% bootstrap interval for test ROC-AUC: history 0.72-0.84, history + Groundhog 0.75-0.87.

**Check (all of ApacheJIT):** 540 test commits (22% risky). History 0.761, Kamei 0.761, diff size 0.748,
Groundhog 0.773, history + Groundhog **0.776** (interval 0.73-0.82), F1 0.51.

Groundhog cost $0.19 for both setups (1,687 calls).

## How to read the gap

- **DRS-OSS reports no per-project numbers**, and its model weights are not public, so Kafka-only numbers
  for DRS-OSS are not available. The row above is its pooled number.
- **A pooled ROC-AUC rewards knowing the project.** On DRS-OSS's test window, a score that is only the project's
  past risky rate gets ROC-AUC 0.69. A logistic model on ApacheJIT's 12 metrics plus the project name gets
  0.86 pooled, but 0.72-0.84 inside each project (Kafka 0.80). Without hadoop the project effect mostly goes
  away and the same logistic model gets 0.82. That is level with the baselines in DRS-OSS's own paper
  (CodeReviewer 0.815, JITGNN 0.81), so DRS-OSS's lift over simple models is real, at about +0.07.
- **re on Kafka (0.81) matches those baselines, not DRS-OSS.** With 73 risky test commits the interval is
  wide (0.75-0.87), so this single project can't rule out a smaller gap.
- **ApacheJIT's labels favour big commits.** Diff size alone gets 0.78 on Kafka, and every model sits
  within a few points of it. Groundhog lifts PR-AUC by 9% here (0.567 to 0.618) against 19% on Django
  2023-25 (0.209 to 0.248), where labels are confirmed regressions rather than `git blame` guesses.
- **Labels thin out over time.** On Kafka the risky share falls from 77% to 66% to 27% across train, validation and test.
  Recent bugs had not been found when ApacheJIT was built. So a threshold tuned on validation flags too much on test,
  which pulls F1 down for every model, DRS-OSS included.
- **Top-k recall has a ceiling.** At a 27% risky rate, a perfect ranking finds at most 18.5% of risky commits in
  the top 5%. DRS-OSS's 0.315 at 19% is above the 0.26 ceiling its own risky rate allows.

## Next steps (not done)

- Run all 14 projects pooled with a project feature, to compare with DRS-OSS on its exact headline metric.
- Flink (2,785 test commits in the `total` window) for a tighter single-project number.
