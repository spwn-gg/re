# Trade-off between regressions that slip through fast-track and share of changes fast-tracked.
# Best available out-of-time score per repo:
#   Django, QEMU: history + Groundhog, repo stack (year Y trained on years <= Y-2), 2023-25 (QEMU sample reweighted)
#   flask, pandas: per-repo history + Groundhog through the general stack, 2021-25 (labels from git blame)
# Also: if one escaped regression costs R reviews, fast-track while the marginal risky rate is below 1/R;
# the best cut maximizes (share fast-tracked) - R * (risky changes fast-tracked per change).
import json, sys, warnings, numpy as np; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from respwn.hybrid import HybridModel
from respwn_eval import fasttrack, llm_pilot, replay
from respwn_eval.store import Store
G = 'baseten/groundhog-1'
general = HybridModel.load('data/general.pkl')


def gold(db):
    st = Store(db); llm_pilot.init(st)
    labels = st.labels(replay.ts('2021-01-01'), replay.ts('2026-01-01'))
    hist = dict(st.db.execute('SELECT sha, score FROM history_scores'))
    rows = [(l, llm_pilot.cached(st, l.sha, G)) for l in labels]
    rows = [(l, d) for l, d in rows if d and l.sha in hist]
    n_safe = sum(not l.risky for l in labels); s_safe = sum(not l.risky for l, _ in rows)
    w = {l.sha: 1.0 if l.risky else n_safe / s_safe for l, _ in rows}
    comb = fasttrack.rolling_combined_scores([(l, hist[l.sha], d, w[l.sha]) for l, d in rows])
    ls = [l for l, _ in rows if l.sha in comb]
    return [comb[l.sha] for l in ls], [l.risky for l in ls], [w[l.sha] for l in ls]


def szz(name):
    st = Store(f'data/{name}.sqlite'); llm_pilot.init(st)
    labels = st.labels(replay.ts('2021-01-01'), replay.ts('2026-01-01'))
    hist = fasttrack.rolling_history_scores(st, range(2016, 2026), replay.ts('2000-01-01'))
    ls = [(l, llm_pilot.cached(st, l.sha, G)) for l in labels]
    ls = [(l, d) for l, d in ls if d and l.sha in hist]
    s = [general.combine(hist[l.sha], d['signals']['risk_score'], d['p']) for l, d in ls]
    return s, [l.risky for l, _ in ls], [1.0] * len(ls)


def curve(s, y, w):
    s, y, w = map(np.asarray, (s, y, w)); y = y.astype(bool)
    o = np.argsort(s, kind='stable'); s, y, w = s[o], y[o], w[o]
    cov = np.cumsum(w) / w.sum(); miss = np.cumsum(y) / y.sum()
    base = y.sum() / w.sum()
    keep = np.r_[s[1:] != s[:-1], True]  # only cut between distinct scores
    cov, miss = np.r_[0, cov[keep]], np.r_[0, miss[keep]]
    pts = [(float(m), float(c)) for m, c in zip(miss, cov)]
    out = {'base': float(base), 'n': int(len(y)), 'risky': int(y.sum())}
    # thin the curve for plotting: one point per 0.5% of miss rate
    grid = np.linspace(0, 1, 201)
    out['curve'] = [[float(g), float(cov[np.searchsorted(miss, g, side='right') - 1])] for g in grid]
    out['at'] = {f'{m:.3f}': float(cov[np.searchsorted(miss, m, side='right') - 1]) for m in (0.025, 0.05, 0.10, 0.20)}
    out['best'] = {}
    for R in (10, 25, 50, 100, 200):
        val = cov - R * base * miss
        i = int(np.argmax(val))
        out['best'][R] = {'fast_tracked': float(cov[i]), 'slip': float(miss[i]),
                          'regressions_per_1000_fast_tracked': float(1000 * base * miss[i] / cov[i]) if cov[i] else 0.0}
    return out


res = {'Django': curve(*gold('data/django.sqlite')), 'QEMU': curve(*gold('data/qemu.sqlite')),
       'flask': curve(*szz('flask')), 'pandas': curve(*szz('pandas'))}
json.dump(res, open('docs/fast-track-tradeoff.json', 'w'), indent=1)
for k, v in res.items():
    print(f"== {k}: {v['n']} changes, {v['risky']} risky ({v['base']:.1%}); fast-tracked at slip 2.5/5/10/20%: "
          + ' / '.join(f'{c:.0%}' for c in v['at'].values()))
    for R, b in v['best'].items():
        print(f"   regression = {R:>3} reviews: fast-track {b['fast_tracked']:.0%}, slip {b['slip']:.1%}, "
              f"{b['regressions_per_1000_fast_tracked']:.1f} regressions per 1000 fast-tracked")
