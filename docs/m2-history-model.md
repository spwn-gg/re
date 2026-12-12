# Milestone 2: history model on Django

Rolling yearly evaluation (Mark's decision): for each test year, both models train
only on commits whose 1-year label window closed before that year began. PR-AUC per
test year; "pooled" combines all five test years (baselines pooled by within-year rank).
Labels use the "breakage" mode (Mark's decision): "Regression in <sha>", plus
"introduced in/by <sha>" or "caused by <sha>" when the text before it names a failure.
Clone at django/django main 56b3b1bf02 (2026-12-12).

| Test year | Train commits (risky) | Test commits (risky) | random | diff_size | logistic | boosted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 8155 (131) | 1257 (43) | 0.029 | 0.138 | 0.116 | 0.087 |
| 2022 | 9493 (169) | 976 (46) | 0.053 | 0.122 | 0.163 | 0.186 |
| 2023 | 10750 (212) | 966 (41) | 0.048 | 0.149 | 0.237 | 0.207 |
| 2024 | 11726 (258) | 885 (22) | 0.032 | 0.145 | 0.253 | 0.140 |
| 2025 | 12696 (299) | 958 (47) | 0.051 | 0.099 | 0.195 | 0.159 |
| pooled | | | 0.039 | 0.116 | 0.173 | 0.141 |

Pooled over 2021-2025 (5,042 commits, 199 risky, 3.9%):

| Scorer | PR-AUC | ROC-AUC | Recall in top 10% |
| --- | ---: | ---: | ---: |
| random | 0.039 | 0.498 | 0.10 |
| diff size | 0.116 | 0.760 | 0.34 |
| logistic | 0.173 | 0.797 | 0.39 |
| boosted | 0.141 | 0.783 | 0.38 |

Calibration error (expected, 10 bins) stays between 0.014 and 0.022 for both models in every year.

**Gate:** logistic beats diff size on pooled PR-AUC (0.173 vs 0.116) and in 4 of 5 years
(not 2021). Boosted trees trail logistic in 3 of 5 years.

Strongest logistic weights (2025 model, per standard deviation of log feature):
known regressions in the touched files (+0.93), code lines changed (+0.71), "Fixed #"
commits (+0.53), prior commits to the files (-0.47), change entropy (+0.47), docs-only (-0.44).
