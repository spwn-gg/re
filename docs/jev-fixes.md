# Jev as the bug-fix detector for SZZ labels

Mark asked (2026-12-13): can Jev deciding whether a commit is a fix improve scores? He chose the
message-only variant. Code: `respwn_eval/fixclass.py`; script: `scripts/jev_fix_eval.py`.

Repos that never name the culprit commit (flask, pandas) get labels from SZZ: blame the lines each
bug fix changed. Which commits are fixes was a keyword rule ("fix", "bug", ...). Now `typesafe/jev-1.14`
reads each commit message and answers "does this fix a bug?"; the 11% of commits it is most sure
about count as fixes (`FIX_SHARE`).

Cost: $0.016 per 1,000 commits (54k commits over Django, flask and pandas: $0.88). No errors.

## Django test (confirmed regressions as ground truth)

Train the history model on SZZ labels only (as on a repo without culprit references), test on
confirmed regressions, 2021-2025 rolling:

| fixes chosen by | PR-AUC | ROC-AUC |
|---|---|---|
| keyword rule (generic, current) | 0.138 | 0.794 |
| Jev p >= 0.5 | 0.147 | 0.797 |
| Jev top 6% | 0.155 | 0.791 |
| **Jev top 11%** | **0.167** | 0.796 |
| Jev top 18% | 0.159 | 0.799 |
| Jev p >= 0.95 (also ~11% on Django) | 0.167 | 0.796 |
| keyword AND Jev >= 0.5 | 0.150 | 0.799 |
| rule hand-tuned for Django (milestone 2) | 0.166 | 0.800 |

Label quality (SZZ risky vs confirmed regressions): keyword precision 0.116 / recall 0.649;
Jev p >= 0.95 0.315 / 0.581. Known fix commits caught: keyword 460/492, Jev (p >= 0.5) 487/492.

A probability cut-off does not transfer: only 1% of flask commits reach p >= 0.95 (23 fixes,
10 risky labels), while pandas has 11%. A share of commits does.

## Regression found and fixed

Making fix keywords generic for any repo (PR 3) made Django's "Fixed #1234" subjects count as fixes
(56% of commits), and the default history model (gold + SZZ) fell from 0.186 to 0.143. With Jev fixes
it is back to 0.178. Django history + Groundhog on 2023-2025: 0.248 vs Groundhog alone 0.233
(was 0.259 before v4 features). Cold-start general model unchanged (Django 0.264, QEMU 0.149).

## flask and pandas

| repo | keyword fixes | Jev top 11% | risky labels keyword -> Jev |
|---|---|---|---|
| flask | 21% of commits | 421 (p >= 0.71) | 4.5% -> 4.8% |
| pandas | 29% | 3,875 (p >= 0.95) | 14.5% -> 5.5% |

Hand check: keyword-only "fixes" are mostly docs, typos, lint and tests ("DOC: fix slashes...",
"CLN: fix flake8 warnings", "Fix typos in CHANGES.rst"); Jev's top 11% read as real bug fixes. On
pandas, risky labels fall to 5.5%, close to the ~4% confirmed rate on Django and QEMU.

## Use

`onboard` and `silver` take `--fixes jev|keyword` (default jev). Jev sends commit messages (not code)
to OpenRouter; `--fixes keyword` keeps setup local.
