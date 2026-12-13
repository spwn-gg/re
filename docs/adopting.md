# Adopting respwn: how to write commits and PRs it can learn from

respwn learns what a risky change looks like from your own history: a change is **risky** if,
within a year, a later change has to fix something it broke. It reads only git (commit messages,
diffs, authors, dates). It never reads your issue tracker, PR comments or CI. So whatever your team
wants respwn to know has to end up **in the commit message on your main branch**.

You can start using respwn on any repo today. These conventions make its scores sharper over time.

## The one habit that matters most: name the culprit when you fix a regression

When a change fixes something an earlier change broke, add a trailer naming that earlier commit:

```
Fix crash when saving an empty form

The validation added in a1b2c3d4e5f6 assumed at least one field.

Fixes: a1b2c3d4e5f6 ("Validate required form fields")
```

respwn accepts any of these (case does not matter):

| wording | example |
|---|---|
| `Fixes:` trailer at the start of a line (preferred) | `Fixes: a1b2c3d4e5f6 ("subject")` |
| "Regression in" | `Regression in a1b2c3d4e5f6.` |
| "regression introduced in/by", "regression caused by", "regression from" | `Regression introduced by a1b2c3d4e5f6.` |
| "introduced in/by" or "caused by", when a failure word comes just before it (crash, broken, bug, error, fail, wrong, incorrect, regression) | `Crash caused by a1b2c3d4e5f6.` |

Rules for the sha:

- **Use the sha as it appears on your main branch.** In repos that squash-merge, that is the squash
  commit on main, not a commit from the PR branch (branch commits disappear after the squash). In
  merge-based repos, use the patch commit itself, not the merge commit.
- At least 7 hex characters; 12 or more avoids ambiguity.
- One trailer per culprit. If two earlier changes combined to cause the bug, add two lines.

Why this matters: each named culprit is a confirmed label. A repo with **100 or more** such
references in the last three years is labelled from them directly ("explicit" mode), which is how
the best results in this project were reached (Django, QEMU). Below that, respwn falls back to
guessing culprits with `git blame` on the lines each bug fix changed (SZZ), which is noisier.

`Fixes #123` and other issue references do **not** count: they name tickets, not commits, and many
projects put them on every change, features included.

## Make sure the trailer survives the merge

The trailer must be in the commit that lands on main. Check your merge settings:

- **GitHub, squash merging:** Settings > General > Pull Requests > "Allow squash merging", default
  commit message "Pull request title and description". The `Fixes:` line then goes in the PR
  description. With "Default message" GitHub uses the branch commit messages instead, so put the
  trailer in a commit message.
- **GitHub, rebase merging or merge commits:** put the trailer in the commit message itself.
- **GitLab:** if you squash, include `%{description}` (or `%{all_commits}`) in the squash commit
  template (Settings > Merge requests).
- **Gerrit, mailing-list workflows:** the commit message is already what lands; nothing to change.

A PR template that reminds authors is in [the section below](#a-pr-template-to-copy).

## Other habits that help

1. **Write a real description.** The LLM part of the score reads the commit message and the diff.
   "Update stuff" gives it nothing; a sentence on what changed and why helps it judge risk.
2. **Say "fix" when it is a bug fix, and keep fixes focused.** When no culprit is named, respwn
   treats a commit as a bug fix if its subject uses a word like fix, bug, crash, regression, leak,
   race, broken, correct or prevent, and then blames the code lines the fix changed. Docs, typo,
   test, lint and CI fixes are ignored, and fixes touching more than 20 files are skipped. A fix
   bundled with a refactor blames innocent commits, so land them separately.
3. **One logical change per commit on main.** respwn scores each mainline commit (squash and
   rebase repos) or each non-merge patch (merge-based repos). Smaller, single-purpose changes get
   more precise scores.
4. **Revert with `git revert`** and keep its "This reverts commit <sha>." line. Reverts are not used
   as risk labels by default (they include many non-bug reverts), but keeping the standard text keeps
   that option open.
5. **Don't rewrite main.** Labels point at shas; force-pushing main breaks them.

## What to expect when you onboard

```sh
cd path/to/your/repo
respwn-eval --repo . --db .respwn/db.sqlite onboard --out .respwn/model.json
respwn score --model .respwn/model.json <commit>
```

- Add `.respwn/` to your `.gitignore`. The model file is JSON (numbers only), safe to share.
- `onboard` detects your history style (squash vs merge-based) and your label source (explicit
  culprit references vs `git blame` guessing).
- Commits younger than 365 days are not labelled, because their bugs may not have been found yet.
  A repo needs a few years of history for respwn to learn from it.
- Until your repo has **50 risky labels**, it is scored with the general model (trained on Django
  and QEMU). After that it gets its own history model, put on the same scale, so **high** (15%+),
  **medium** (5%+) and **low** mean the same thing on every repo.
- The fast-track cut-off is set per repo from its own history, aiming to let at most 5% of risky
  changes through. See [fast-track.md](fast-track.md).

Starting the trailer habit today pays off a year later, when those fixes start labelling the
changes they name.

## Privacy

`respwn score` sends the commit message and diff to an LLM through OpenRouter, using your own
`OPENROUTER_API_KEY`. Pass `--no-llm` to score with the history model only; then no code leaves the
machine. Nothing is ever pushed or posted anywhere.

## A PR template to copy

Save as `.github/pull_request_template.md` (GitHub) or `.gitlab/merge_request_templates/Default.md`:

```markdown
## What and why

<!-- One or two sentences. This text becomes the commit message on main. -->

## Does this fix a regression?

<!-- If an earlier change broke something and this PR fixes it, name it on its own line,
     using the sha on main. Delete this section otherwise. -->

Fixes: <sha> ("<subject of the commit that broke it>")
```

## A commit-msg check (optional)

To nudge authors, this hook warns when a commit says it fixes a bug but names no culprit. Save it
as `.git/hooks/commit-msg` and make it executable:

```sh
#!/bin/sh
msg=$(cat "$1")
if printf '%s' "$msg" | head -1 | grep -qiE '\b(fix(es|ed)?|regression|crash|broken)\b' &&
   ! printf '%s' "$msg" | grep -qiE '^fixes: [0-9a-f]{7,}|regression (in|introduced|caused|from) [0-9a-f]{7,}'; then
  echo "hint: if this fixes a regression, add 'Fixes: <sha> (\"subject\")' naming the change that caused it." >&2
fi
exit 0
```
