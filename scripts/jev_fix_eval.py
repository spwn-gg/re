# Does Jev deciding "is this a bug fix" improve SZZ labels? (Mark, 2026-12-13; message-only, his pick)
#   classify: python scripts/jev_fix_eval.py classify django [budget]
#   evaluate: python scripts/jev_fix_eval.py eval django
import random, sys, warnings, numpy as np; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from respwn.git import run_git
from respwn.history import is_fix_subject
from respwn_eval import fixclass, replay
from respwn_eval.labels import mainline
from respwn_eval.silver import szz_links
from respwn_eval.store import Store

MODEL = 'typesafe/jev-1.14'
REPOS = {  # name: (path, history mode, SZZ since, gold labels?)
    'django': ('../bench/django', 'first-parent', '2014-01-01', True),
    'flask': ('../bench/flask', 'no-merges', '2000-01-01', False),
    'pandas': ('../bench/pandas', 'first-parent', '2000-01-01', False),
}

def main():
    cmd, name = sys.argv[1], sys.argv[2]
    path, merges, since, has_gold = REPOS[name]
    st = Store(f'data/{name}.sqlite')
    commits = [s for s, t in mainline(path, merges=merges) if t >= replay.ts(since)]
    subjects = dict(l.split('\x1f', 1) for l in run_git(path, 'log', '--format=%H\x1f%s', '--all').splitlines() if '\x1f' in l)

    if cmd == 'classify':
        budget = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
        print(name, len(commits), 'commits')
        print(fixclass.run(path, st, commits, MODEL, budget=budget))
        return

    p = fixclass.cached(st, MODEL)
    done = [s for s in commits if s in p]
    print(f'== {name}: {len(done)}/{len(commits)} commits classified')
    kw = {s for s in done if is_fix_subject(subjects.get(s, ''))}
    jev = {s for s in done if p[s] >= 0.5}
    print(f'fixes: keyword {len(kw)} ({len(kw)/len(done):.0%}), Jev {len(jev)} ({len(jev)/len(done):.0%}), both {len(kw & jev)}')

    if has_gold:  # fix commits that name their culprit are certainly bug fixes: how many does each rule catch?
        gold_fixes = {f for l in st.labels() for f in l.fixes} & set(done)
        print(f'known fixes caught: keyword {len(gold_fixes & kw)}/{len(gold_fixes)}, Jev {len(gold_fixes & jev)}/{len(gold_fixes)}')

    links = {'keyword': szz_links(path, since=since, merges=merges, fix_shas=kw),
             'jev': szz_links(path, since=since, merges=merges, fix_shas=jev)}
    print({k: len(v) for k, v in links.items()}, 'links')
    labelled = st.labels(replay.ts(since), None)
    ctime = {l.sha: l.commit_time for l in labelled}
    # computed here, not via the store: the silver table keys on (fix, bug), so a second SZZ set would be dropped
    risky = {k: {x.bug_sha for x in v if x.bug_sha in ctime and 0 <= x.fix_time - ctime[x.bug_sha] <= 365 * replay.DAY}
             for k, v in links.items()}
    for k in links:
        r = risky[k] & {l.sha for l in labelled}
        print(f'SZZ risky ({k} fixes): {len(r)} of {len(labelled)} ({len(r)/len(labelled):.1%})')
        if has_gold:
            gold = {l.sha for l in labelled if l.risky}
            print(f'   vs confirmed regressions: precision {len(r & gold)/max(1,len(r)):.3f}, recall {len(r & gold)/len(gold):.3f}')

    if has_gold:  # Mark's default: train on gold + SZZ, test on gold. Which SZZ helps more?
        for k in links:
            extra = risky[k]
            res = replay.rolling(st, [2021, 2022, 2023, 2024, 2025], replay.ts('2015-01-01'), kinds=('logistic',),
                                 train_label=lambda l, e=extra: l.risky or l.sha in e)['pooled']['logistic']
            print(f'history model trained on gold + SZZ({k}): PR {res["pr_auc"]:.3f} ROC {res["roc_auc"]:.3f} top10% {res["recall_at_10pct"]:.0%}')
    else:  # no ground truth: spot-check disagreements by hand
        random.seed(0)
        for k, s in [('Jev only', sorted(jev - kw)), ('keyword only', sorted(kw - jev))]:
            print(f'-- {k} ({len(s)}), sample:')
            for sha in random.sample(s, min(15, len(s))):
                print(f'   {p[sha]:.2f} {sha[:10]} {subjects.get(sha, "")[:100]}')


if __name__ == "__main__":
    main()
