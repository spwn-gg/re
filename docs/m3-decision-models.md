# Milestone 3: Groundhog decision model on Django

Model: `baseten/groundhog-1` via OpenRouter's Decisions API. One call per commit with the
commit message and diff (up to 12,000 characters, code files first). It answers a
low/medium/high risk question, a "needs a fix within a year" yes/no probability, and the
8 structured risk signals. Cost: $0.31 for all 5,041 test commits (about $0.00006 each).
Test labels are the original ones, the same as milestones 1 and 2.

## Full test stream, 2021-2025 (5,041 commits, 199 risky)

| Scorer | PR-AUC | ROC-AUC | Recall in top 10% |
| --- | ---: | ---: | ---: |
| diff size | 0.115 | 0.762 | 34% |
| history model (milestone 2 default) | 0.186 | 0.816 | 40% |
| Groundhog "needs fix" probability | 0.143 | 0.823 | 42% |
| **Groundhog low/medium/high (expected level)** | **0.261** | **0.854** | **53%** |

By year (PR-AUC, history vs Groundhog): 2021 0.174 vs 0.250, 2022 0.181 vs 0.384,
2023 0.289 vs 0.304, 2024 0.258 vs 0.233, 2025 0.185 vs 0.197.

## Combining with history, 2023-2025 (trained only on years whose labels had closed)

| Scorer | PR-AUC | ROC-AUC | Recall in top 10% | Calibration error |
| --- | ---: | ---: | ---: | ---: |
| history model | 0.213 | 0.825 | 44% | 0.014 |
| Groundhog low/medium/high | 0.233 | 0.841 | 49% | (not calibrated) |
| **history + Groundhog verdict** | **0.259** | **0.851** | **50%** | **0.010** |
| history + Groundhog verdict + 8 signals | 0.244 | 0.853 | 49% | 0.008 |

The 8 structured signals add nothing on top of the verdict.

## Low / medium / high cuts, 2023-2025

| Cut | Low | Medium | High |
| --- | --- | --- | --- |
| Groundhog's own verdict | 88% of commits, 44% of risky | 12%, 56% of risky | 0% (3 commits in 5 years) |
| Combined score, top 5% high, next 15% medium | 80%, 32% of risky (1.6% risky) | 15%, 35% (9.3%) | 5%, 33% (25.5%) |
| Combined score, top 10% high, next 20% medium | 70%, 15% of risky (0.9% risky) | 20%, 35% (6.8%) | 10%, 50% (19.6%) |
| Combined probability: high at 15%+, medium at 5%+ | 77%, 24% of risky (1.2%) | 17%, 37% (8.8%) | 6%, 39% (23.6%) |

## Memorization check

Groundhog is built on Gemma 4 and may have seen Django's history. Two checks found no sign
it relies on that: removing the commit message (diff only) leaves ROC-AUC unchanged on a
599-commit sample (0.851 vs 0.848), and it still beats the history model in 2025. Its edge
is largest in 2021-2022, though, so some memorization of older commits can't be ruled out.
A clean answer needs commits from after the model's training cutoff, whose labels won't be
complete until late 2027.

## Jev 1.14 compared (added after Groundhog)

`typesafe/jev-1.14`, same questions and inputs, all 5,042 test commits, $0.40 including the sample.

| Scorer, full 2021-2025 | PR-AUC | ROC-AUC | Recall in top 10% |
| --- | ---: | ---: | ---: |
| history model | 0.186 | 0.816 | 40% |
| Groundhog verdict | **0.261** | 0.854 | **53%** |
| Jev verdict | 0.215 | 0.856 | 48% |
| Groundhog and Jev averaged (by rank) | 0.264 | 0.862 | 53% |

PR-AUC by year, Groundhog vs Jev: 2021 0.250 vs 0.208, 2022 0.384 vs 0.302, 2023 0.304 vs 0.241,
2024 0.233 vs 0.249, 2025 0.197 vs 0.181.

| Combined with history, 2023-2025 | PR-AUC | ROC-AUC | Recall in top 10% | Calibration error |
| --- | ---: | ---: | ---: | ---: |
| history + Groundhog | **0.259** | 0.851 | 50% | 0.010 |
| history + Jev | 0.242 | 0.853 | 49% | 0.009 |
| history + both | 0.256 | 0.857 | 49% | 0.011 |

Jev's own verdict: medium for 23% of commits, holding 73% of risky ones; high for 3 commits, none risky.
Both models rank about equally well overall (ROC-AUC), but Groundhog puts more risky commits at the very
top (PR-AUC), which is what reviewers see first. Using both costs twice as much for no clear gain.
