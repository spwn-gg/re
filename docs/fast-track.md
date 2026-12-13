# Fast-track: find the low-risk changes

Mark (2026-12-13): instead of ranking every change, identify the ones safe to fast-track.
Script: `scripts/fast_track_eval.py`. All scores are out-of-time.

**Coverage** = share of changes marked low risk. **Miss rate** = share of all risky changes that land
in the low group. A random pick has coverage equal to its miss rate.

## Coverage at a given miss rate

| repo, test years | scorer | miss <= 5% | miss <= 10% | miss <= 20% | risky rate in fast-track (at 5%) |
|---|---|---|---|---|---|
| Django 2023-25 (3.9% risky) | diff size (2021-25) | 24% | 42% | 56% | 0.76% |
| | history model | 42% | 55% | 66% | 0.43% |
| | Groundhog verdict | 43% | 54% | 69% | 0.42% |
| | **history + Groundhog** | **49%** | **57%** | **74%** | **0.37%** |
| QEMU 2023-25 (3.7%, sample reweighted) | diff size (2021-25) | 23% | 32% | 51% | 0.74% |
| | history model | 23% | 39% | 57% | 0.79% |
| | Groundhog verdict | 30% | 41% | 60% | 0.61% |
| | **history + Groundhog** | **35%** | **44%** | **62%** | **0.53%** |
| flask 2021-25 (2.7%, blame labels, 22 risky) | diff size | 53% | 55% | 66% | 0.23% |
| | general model | 52% | 66% | 76% | 0.24% |
| | per-repo model | 60% | 70% | 74% | 0.20% |
| pandas 2021-25 (9.4%, blame labels) | diff size | 26% | 36% | 52% | 1.59% |
| | general model | 24% | 31% | 44% | 1.94% |
| | per-repo model | 37% | 47% | 59% | 1.26% |

Reading: on Django, the combined score can fast-track about half of all changes while letting
through 5% of the risky ones; inside that half, 0.37% of changes are risky (10x below the 3.9% base).
On QEMU it is about a third. Flask and pandas have no Groundhog runs (history only) and noisier labels.

The fast-track cut-off has to be set per repo from its own labelled history: the score level that
gives 5% misses differs between repos.

## Fix detection (same PR)

Mark kept the keyword rule as the default (`--fixes keyword`; Jev opt-in with `--fixes jev`). The rule
now ignores issue-closing references ("Fixed #123", which Django puts on most commits) and docs/test/lint
fixes. Django default history model: 0.179 PR-AUC (was 0.143 after PR 3, 0.186 in milestone 2).

## The fast-track flag (Mark's decisions, 2026-12-13)

`respwn score` now prints `"fast_track": true|false`. The promise is that at most 5% of risky changes
get fast-tracked. To keep it when a repo drifts, each cut-off aims for 2.5% on past data.

Hold-out check (`scripts/fast_track_holdout.py`, cut set on years up to 2023 and applied to 2024-25):

| repo / score | aimed at 5%: fast-tracked, risky slipped in | aimed at 2.5%: fast-tracked, slipped in |
|---|---|---|
| Django, history | 42%, 2.9% | 39%, 2.9% |
| Django, history + Groundhog | 50%, 4.3% | 35%, 1.4% |
| QEMU, history | 28%, 6.9% | 21%, 5.0% |
| QEMU, history + Groundhog | 26%, 2.8% | 19%, 2.4% |
| pandas, per-repo history | 37%, 10.6% | 31%, 3.5% |

Flask has only 4 risky changes in 2024-25 (its labels are too recent to judge).

Cut-offs are stored on the model: `cut_history` (no LLM) and `cut_combined` (with Groundhog).
- `train-hybrid` and `train-general` set them from out-of-time scores (stack: year Y trained on years <= Y-2).
- `onboard` sets `cut_history` for a per-repo model from that model's scores over the repo's labelled
  history. The combined cut-off comes from the general model. A repo still in general mode uses the
  general cut-offs.
