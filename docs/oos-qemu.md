# Out-of-sample test: QEMU

QEMU is C, hardware emulation, merge-based, a different team and process from Django. Labels:
a patch is risky if a later patch carries a `Fixes: <sha>` trailer naming it within 365 days.
117,806 patches labelled, 2,481 risky. The convention took hold around 2018, so models
train from 2018 on. Test: 2021-2025, 39,725 patches, 1,401 risky (3.5%). All work ran on a
local read-only clone.

## History model only (full test stream)

| Scorer | PR-AUC | ROC-AUC | Recall in top 10% |
| --- | ---: | ---: | ---: |
| random | 0.035 | 0.498 | 9% |
| diff size | 0.080 | 0.723 | 28% |
| Django-trained, used unchanged | 0.086 | 0.715 | 30% |
| Django-trained, Django-only features removed | 0.092 | 0.725 | 32% |
| QEMU-retrained (rolling, as on Django) | **0.105** | **0.749** | **35%** |

## With Groundhog (4,001-patch sample: all 1,401 risky + 2,600 safe; PR-AUC reweighted to the full stream; $0.37)

| Scorer | PR-AUC 2023-2025 | ROC-AUC 2023-2025 |
| --- | ---: | ---: |
| diff size | 0.089 | 0.729 |
| history, Django-trained (cold start) | 0.089 | 0.710 |
| history, QEMU-retrained | 0.128 | 0.759 |
| Groundhog verdict | 0.147 | 0.782 |
| combined, Django-trained, used unchanged (cold start) | 0.152 | 0.789 |
| **combined, QEMU-retrained** | **0.182** | **0.800** |

Low/medium/high at the 15% / 5% cuts, 2023-2025:
- Cold start (Django-trained): high 1.1% of patches holding 9% of risky ones; low holds 57% of risky.
  Mean predicted risk 2.3% vs actual 3.7%, so it under-flags.
- QEMU-retrained: high 3.2% holding 21%; low holds 43%. Mean predicted 3.0% vs actual 3.7%.

## What this says
- The approach carries over: on a new language and codebase, the same pipeline beats Groundhog
  alone by about 24% PR-AUC (0.182 vs 0.147) once it has the repo's own labels.
- With no labels (cold start), the Django-trained score still matches or slightly beats Groundhog
  alone, but its probabilities run low, so the low/medium/high labels under-flag.
- Retraining on the repo's own history is where most of the gain comes from; it needs a label source.
