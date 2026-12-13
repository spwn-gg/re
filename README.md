# respwn

**Estimate the risk that a code change will need a later fix.**

respwn scores a commit or pull request with the chance that, within a year, another change will
have to fix something it broke. It learns from your repository's own history (which past changes
needed fixes) and can add the verdict of an LLM that reads the diff. Scores come in three buckets,
**high** (15%+), **medium** (5%+) and **low**, plus a **fast-track** flag for changes safe to
review lightly.

> Status: early research release (0.x). The command line and model format may change.
> The bundled general model (`src/respwn/models/general.json`) is not published yet; until it
> is, `onboard` needs `--general` pointing at a model you built with `respwn-eval train-general`.

## How well it works

Measured out-of-time (trained on earlier years, tested on later ones) against confirmed
regressions. PR-AUC, where a random guess scores the share of risky changes (2-4%):

| repo | history model | history + LLM verdict |
|---|---|---|
| Django 2021-25 | 0.186 | 0.261 |
| QEMU | 0.105 | 0.182 |

On Django the combined score can fast-track about half of all changes while letting through
only 5% of the risky ones. Details: [docs/fast-track.md](docs/fast-track.md),
[docs/any-repo.md](docs/any-repo.md), [docs/m3-decision-models.md](docs/m3-decision-models.md).

## Quick start on your repo

```sh
pip install git+https://github.com/spwn-gg/re
cd path/to/your/repo        # any local checkout; respwn only runs read-only git commands

respwn-eval --repo . --db .respwn/db.sqlite onboard --out .respwn/model.json
respwn score --model .respwn/model.json <commit>           # history + LLM verdict
respwn score --model .respwn/model.json --no-llm <commit>  # nothing leaves the machine
```

`onboard` labels your history, then uses the bundled general model until your repo has 50
confirmed risky changes, after which it trains a model of its own. Model files ending in `.json`
hold only numbers, so they are safe to share and download; never load a `.pkl` model you did
not make yourself.

The LLM verdict uses `baseten/groundhog-1` through [OpenRouter](https://openrouter.ai) and your
own `OPENROUTER_API_KEY`. It sends the commit message and diff. Without a key, or with
`--no-llm`, the history model alone is used.

## Help respwn learn: name the culprit when you fix a regression

respwn reads only git. The single most useful habit is a trailer on every regression fix:

```
Fixes: a1b2c3d4e5f6 ("Validate required form fields")
```

using the sha of the breaking change as it appears on your main branch. With enough of these
(100+ in three years) respwn labels your repo from them directly instead of guessing with
`git blame`. Merge settings, a PR template and a commit hook to copy are in
**[docs/adopting.md](docs/adopting.md)**.

## How it works

- **Labels.** A change is risky if a later change on main names it as the cause of a bug
  ("Regression in <sha>", `Fixes: <sha>`, ...) within 365 days. Repos without such references
  are labelled with SZZ: `git blame` on the lines each bug fix changed.
- **History model.** A calibrated logistic model over features such as file age, churn, number
  of authors, past regressions in the touched files, author experience and change spread. Every
  feature is computed from a snapshot pinned to the commit, so nothing can see the future.
- **LLM verdict.** A decision model reads the message and diff and returns low/medium/high plus
  a needs-fix probability. A small stacked model combines it with the history score and is
  calibrated to confirmed regressions.

## Research and benchmark

The results above come from a local benchmark on Django's history, with QEMU, flask and pandas
as out-of-sample checks. The benchmark only ever reads local clones: nothing is pushed, posted
or sent to those projects, and the harness enforces this on benchmark clones (no push URL, no code
host tokens; recognised by their origin URL).

```sh
uv venv && uv pip install -e '.[dev]'
respwn-eval --repo bench/django clone            # clone with push disabled
respwn-eval --repo bench/django labels           # labels, 1 year horizon
respwn-eval --repo bench/django extract-history  # history features
respwn-eval --repo bench/django silver           # SZZ and revert links
respwn-eval --repo bench/django rolling          # rolling yearly evaluation
pytest
```

Write-ups per milestone are in [docs/](docs/): baselines (`m1-baselines.md`), history model
(`m2-history-model.md`), LLM decision models (`m3-decision-models.md`), QEMU (`oos-qemu.md`), any
repo (`any-repo.md`), fix detection (`jev-fixes.md`) and fast-track (`fast-track.md`).

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Licensed under the
[Apache License 2.0](LICENSE).
