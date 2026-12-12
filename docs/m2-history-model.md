# Milestone 2: history model on Django

Rolling yearly evaluation (Mark's decision): for each test year, both models train
only on commits whose 1-year label window closed before that year began. Test scores
always use the original labels ("Regression in <sha>", plus "introduced in/by" or
"caused by" next to failure words; Mark's decision). Clone at django/django main 56b3b1bf02 (2026-12-12).

**Default model (Mark's decisions):** milestone 2 history features, trained on the original
labels plus SZZ blame-traced labels, then recalibrated to the original labels so the output
stays "chance of a confirmed regression within a year". The richer feature groups
(familiarity, recent churn, co-change, tests) are computed but left out of the model.

PR-AUC per test year; "pooled" combines all five test years.

| Test year | Train commits (risky) | Test commits (risky) | random | diff_size | logistic | boosted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 8155 (432) | 1257 (43) | 0.029 | 0.138 | 0.174 | 0.131 |
| 2022 | 9493 (505) | 976 (46) | 0.053 | 0.122 | 0.181 | 0.223 |
| 2023 | 10750 (570) | 966 (41) | 0.048 | 0.149 | 0.289 | 0.281 |
| 2024 | 11726 (635) | 885 (22) | 0.032 | 0.145 | 0.258 | 0.210 |
| 2025 | 12696 (695) | 958 (47) | 0.051 | 0.099 | 0.185 | 0.158 |
| pooled | | | 0.039 | 0.116 | 0.186 | 0.179 |

Pooled over 2021-2025 (5,042 commits, 199 risky, 3.9%):

| Scorer | PR-AUC | ROC-AUC | Recall in top 10% |
| --- | ---: | ---: | ---: |
| random | 0.039 | 0.498 | 10% |
| diff size | 0.116 | 0.760 | 34% |
| logistic, original labels only | 0.173 | 0.797 | 39% |
| **logistic, + SZZ labels (default)** | **0.186** | **0.816** | **40%** |
| boosted, + SZZ labels | 0.179 | 0.818 | 42% |

Calibration error (expected, 10 bins) for the default model: 0.009 to 0.022 per year.

Experiments behind these choices: `docs/levers.md`.
