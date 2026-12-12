# Richer history features and extra labels: results

Same setup as milestone 2: Django, rolling yearly test 2021-2025, pooled over 5,042
test commits (199 risky). Test scores always use the original "regression or
breakage" labels, so every row compares directly with milestone 2.

## Extra labels (training only): blame tracing (SZZ) helps, reverts don't

| Training labels | Risky commits in training (2025 model) | Logistic PR-AUC | Logistic top-10% recall | Boosted PR-AUC | Boosted top-10% recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original only (milestone 2) | 299 | 0.172 | 37% | 0.138 | 37% |
| + reverts (114 new) | 361 | 0.159 | 37% | 0.139 | 38% |
| + SZZ (548 new) | 695 | **0.195** | 38% | 0.173 | 41% |
| + both | 747 | 0.194 | 38% | 0.178 | **42%** |

SZZ: for 2,344 bug-fix commits (picked by subject wording), git blame on the lines each
fix changed names the commits suspected of causing the bug. Where Django also names
the culprit explicitly, SZZ finds it 68% of the time, and blames 1.8 commits per fix on
average. Training with SZZ improves logistic PR-AUC in 4 of 5 test years, and boosted in 4 of 5.

## Richer history features: no measurable gain

| Feature set (logistic, original labels) | PR-AUC | Top-10% recall |
| --- | ---: | ---: |
| Milestone 2 features | 0.173 | 39% |
| + author familiarity with the files | 0.171 | 39% |
| + recent churn (30 and 90 days) | 0.169 | 39% |
| + co-change partners left untouched | 0.175 | 38% |
| + code changed without tests | 0.170 | 39% |
| All of them | 0.172 | 37% |

With SZZ labels the picture is the same: 0.192 with milestone 2 features vs 0.195 with all.
Differences this small are within year-to-year noise.
