# Does a fast-track cut-off set on past years keep misses near 5% on later years?
# Cut set on out-of-time scores before 2024, applied to 2024-2025.
import sys, warnings, numpy as np; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from respwn.hybrid import fast_track_cut
from respwn_eval import llm_pilot, replay, fasttrack
from respwn_eval.store import Store
G = 'baseten/groundhog-1'


def check(name, labels, score, weight=None, split=2024, miss=float(sys.argv[1]) if len(sys.argv) > 1 else 0.05):
    weight = weight or {}
    past = [l for l in labels if replay.year_of(l.commit_time) < split and l.sha in score]
    test = [l for l in labels if replay.year_of(l.commit_time) >= split and l.sha in score]
    cut = fast_track_cut([score[l.sha] for l in past], [l.risky for l in past], miss)
    w = lambda l: weight.get(l.sha, 1.0)
    low = [l for l in test if score[l.sha] < cut]
    n_r = sum(l.risky for l in test)
    cov = sum(w(l) for l in low) / sum(w(l) for l in test)
    miss = sum(l.risky for l in low) / n_r
    print(f'| {name} | {sum(l.risky for l in past)} | {cut:.4f} | {cov:.0%} | {miss:.1%} ({sum(l.risky for l in low)}/{n_r}) |')


print('| repo / score | risky used to set cut | cut | 2024-25 fast-tracked | 2024-25 risky that slipped in |')
for name, db in [('Django', 'data/django.sqlite'), ('QEMU', 'data/qemu.sqlite')]:
    st = Store(db); llm_pilot.init(st)
    labels = st.labels(replay.ts('2021-01-01'), replay.ts('2026-01-01'))
    hist = dict(st.db.execute('SELECT sha, score FROM history_scores'))
    check(f'{name}, history', labels, hist)
    rows = [(l, llm_pilot.cached(st, l.sha, G)) for l in labels]
    rows = [(l, d) for l, d in rows if d and l.sha in hist]
    n_safe = sum(not l.risky for l in labels); s_safe = sum(not l.risky for l, _ in rows)
    wt = {l.sha: (1.0 if l.risky else n_safe / s_safe) for l, _ in rows}
    comb = fasttrack.rolling_combined_scores([(l, hist[l.sha], d, wt[l.sha]) for l, d in rows])
    check(f'{name}, history + Groundhog (cut from 2023 only)', [l for l, _ in rows], comb, wt)
for name in ('flask', 'pandas'):
    st = Store(f'data/{name}.sqlite')
    labels = st.labels(replay.ts('2019-01-01'), replay.ts('2026-01-01'))
    sc = fasttrack.rolling_history_scores(st, range(2019, 2026), replay.ts('2000-01-01'))
    check(f'{name}, per-repo history (cut from 2019-23)', labels, sc)
