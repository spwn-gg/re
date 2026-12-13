# re

**re, the risk evaluator: estimate the risk that a code change will need a later fix.**
[re.spwn.gg](https://re.spwn.gg)

re scores a commit or pull request with the chance that, within a year, another change will
have to fix something it broke. It learns from your repository's own history (which past changes
needed fixes) and can add the verdict of an LLM that reads the diff. Scores come in three buckets,
**high** (15%+), **medium** (5%+) and **low**, plus a **fast-track** flag for changes safe to
review lightly.

> Status: early research release (0.x). The command line and model format may change.
> The bundled general model (`src/respwn/models/general.json`) is not published yet; until it
> is, `onboard` needs `--general` pointing at a model you built with `respwn-eval train-general`.

## How well it works

All numbers are out-of-time: trained on earlier years, tested on later ones. PR-AUC is the main
metric; a random guess scores the share of risky changes. Flask and pandas: 2021-25, per-repo
history model, LLM verdict stacked by the general model; Groundhog alone scores 0.153 and 0.248
there (details: [docs/szz-repos-llm.txt](docs/szz-repos-llm.txt)). On Django 2023-25, Groundhog
alone scores 0.233 and the history model 0.209; the combined score needs two closed years to train its
stack, so it starts in 2023.

| repo | labels | random | diff size | history model | history + LLM verdict |
|---|---|---|---|---|---|
| Django 2021-25 | confirmed regressions | 0.039 | 0.116 | 0.179 | **0.248** (2023-25) |
| QEMU | confirmed regressions | 0.035 | 0.080 | 0.105 | **0.182** (2023-25) |
| flask (never seen in training) | `git blame` guesses | 0.027 | 0.109 | 0.211 | **0.216** |
| pandas (never seen in training) | `git blame` guesses | 0.092 | 0.196 | 0.302 | **0.310** |

**Fast-track.** Share of changes re can mark safe while letting through at most 5% of the
risky ones: Django 49%, QEMU 35%, pandas 37%, flask about 60%. On Django the fast-tracked half has
a risky rate of 0.37%, ten times below the 3.9% average.

Details: [docs/any-repo.md](docs/any-repo.md), [docs/fast-track.md](docs/fast-track.md),
[docs/m3-decision-models.md](docs/m3-decision-models.md), [docs/oos-qemu.md](docs/oos-qemu.md).

## For teams: one line in your regression fixes

re reads only git, so it learns from what your commit messages say. When a change fixes a
regression, name the change that caused it, on its own line, using its sha on main:

```
Fixes: a1b2c3d4e5f6 ("Validate required form fields")
```

With 100+ of these in three years, re labels your repo from them directly instead of guessing
with `git blame`. Make sure your squash settings keep the PR description in the commit. Merge
settings, a PR template and a commit hook to copy: **[docs/adopting.md](docs/adopting.md)**.

## Adopt re on your repo

You need Python 3.11+, git, and a local checkout of your repo with its full history (not a
shallow clone). re only runs read-only git commands on it.

**1. Install.** The package and commands are named `respwn`.

```sh
pip install git+https://github.com/spwn-gg/re
```

**2. Add your OpenRouter key** (optional; it adds the LLM verdict, which makes scores clearly
better). re reads it from the `OPENROUTER_API_KEY` environment variable and nowhere else, and
never stores it.

```sh
export OPENROUTER_API_KEY=sk-or-...   # put this in your shell profile (~/.zshrc, ~/.bashrc)
```

In CI, store it as a secret and pass it to the job, for example in GitHub Actions:

```yaml
env:
  OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}
```

Without the variable, re scores with the history model alone and no code leaves your machine.
With it, each scored change's commit message and diff are sent to OpenRouter.

**3. Onboard the repo** (once, then again every few months to pick up new history):

```sh
cd path/to/your/repo
echo '/.respwn/' >> .gitignore
respwn-eval --repo . --db .respwn/db.sqlite onboard --out .respwn/model.json
```

`onboard` labels your history, then uses the bundled general model until your repo has 50
confirmed risky changes, after which it trains a model of its own. It needs no key. (Until the
bundled general model is published, add `--general <file>` with a model built by
`respwn-eval train-general`.) Model files
ending in `.json` hold only numbers, so they are safe to share; never load a `.pkl` model you did
not make yourself.

**4. Score changes.**

```sh
respwn score --model .respwn/model.json HEAD          # a commit: history + LLM verdict
respwn score --model .respwn/model.json --no-llm HEAD # history only, nothing leaves the machine
```

The output gives `probability`, `bucket` (high, medium or low), `fast_track`, and whether the
LLM was used (with the error, if the call failed).

To score an open pull request with several commits, squash it into one local commit first,
keeping the author of its last commit:

```sh
git fetch origin pull/123/head:pr-123      # GitLab: merge-requests/123/head
git checkout --detach origin/main && git merge --squash pr-123 && git commit -q -C pr-123
respwn score --model .respwn/model.json HEAD
git checkout -                             # back to where you were
```

**5. Start naming culprits in regression fixes**, as described
[above](#for-teams-one-line-in-your-regression-fixes). That is what lets re learn your repo.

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

Comparison with DRS-OSS on Kafka, using its own ApacheJIT labels and test window: [docs/drs-oss-kafka.md](docs/drs-oss-kafka.md).

Write-ups per milestone are in [docs/](docs/): baselines (`m1-baselines.md`), history model
(`m2-history-model.md`), LLM decision models (`m3-decision-models.md`), QEMU (`oos-qemu.md`), any
repo (`any-repo.md`), fix detection (`jev-fixes.md`) and fast-track (`fast-track.md`).

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Licensed under the
[Apache License 2.0](LICENSE).
