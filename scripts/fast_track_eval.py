# Fast-track framing (Mark, 2026-12-13): instead of ranking every change, mark the safest ones "low risk".
# Coverage = share of changes marked low. Miss rate = share of all risky changes that land in low.
# Reported: best coverage at miss rate <= 5% / 10% / 20%, and the risky rate inside the fast-track group.
# All scores are out-of-time (trained only on data whose labels were known before the test year).
import sys, warnings, numpy as np; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from sklearn.linear_model import LogisticRegression
from respwn.history import model_features
from respwn.hybrid import HybridModel, stack_features
from respwn.model import RiskModel
from respwn_eval import llm_pilot, replay
from respwn_eval.store import Store

G = 'baseten/groundhog-1'
MISS = (0.05, 0.10, 0.20)


def fast_track(score, y, w=None):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    o = np.argsort(score, kind='stable')
    cw, cr = np.cumsum(w[o]), np.cumsum(y[o])
    tot_w, tot_r = w.sum(), y.sum()
    out = {}
    for m in MISS:
        k = np.searchsorted(cr, m * tot_r, side='right')  # largest prefix with misses <= m
        k = min(k, len(o))
        # do not split ties: back off to a score boundary
        while 0 < k < len(o) and score[o[k - 1]] == score[o[k]]:
            k -= 1
        cov = cw[k - 1] / tot_w if k else 0.0
        rate = cr[k - 1] / cw[k - 1] if k else 0.0
        out[m] = (cov, rate)
    return out, tot_r / tot_w


def report(name, scorers, y, w=None):
    _, base = fast_track(np.zeros(len(y)), y, w)
    print(f'\n== {name}: {len(y)} changes, risky rate {base:.1%}')
    print('| scorer | ' + ' | '.join(f'coverage at miss <= {m:.0%}' for m in MISS) + ' | risky rate in fast-track (5% / 10%) |')
    for k, v in scorers.items():
        r, _ = fast_track(v, y, w)
        print(f'| {k} | ' + ' | '.join(f'{r[m][0]:.0%}' for m in MISS) + f' | {r[0.05][1]:.2%} / {r[0.10][1]:.2%} |')


def rolling_scores(st, years, train_from, label=None):
    """Out-of-time history-model scores: year Y trained on commits whose window closed before Y."""
    out = {}
    for Y in years:
        y0, y1 = replay.ts(f'{Y}-01-01'), replay.ts(f'{Y + 1}-01-01')
        tr, te = replay._rows(st, train_from, y0 - 365 * replay.DAY), replay._rows(st, y0, y1)
        if not te:
            continue
        ty = [label(l) if label else l.risky for l, _ in tr]
        gold = [l.risky for l, _ in tr]
        m = RiskModel('logistic', model_features(tr[0][1])).fit([f for _, f in tr], ty, calibrate_to=gold if ty != gold else None)
        out.update(zip([l.sha for l, _ in te], m.predict([f for _, f in te])))
    return out


def gold_repo(name, db, train_from):
    st = Store(db); llm_pilot.init(st)
    labels = st.labels(replay.ts('2021-01-01'), replay.ts('2026-01-01'))
    hist = dict(st.db.execute('SELECT sha, score FROM history_scores'))
    feats = {l.sha: f for l, f in replay._rows(st, replay.ts('2021-01-01'), replay.ts('2026-01-01'))}
    y = np.array([l.risky for l in labels])
    report(f'{name} 2021-2025, history only', {
        'random': np.random.default_rng(0).random(len(y)),
        'diff size': [feats[l.sha]['lines_changed'] for l in labels],
        'history model': [hist[l.sha] for l in labels],
    }, y)
    # Groundhog results: full stream on Django, a sample (all risky + some safe) on QEMU -> reweight safe
    rows = [(l, llm_pilot.cached(st, l.sha, G)) for l in labels if replay.year_of(l.commit_time) >= 2021]
    rows = [(l, d) for l, d in rows if d]
    yy = np.array([l.risky for l, _ in rows]); n_safe = (~y).sum()
    w = np.where(yy, 1.0, n_safe / (~yy).sum())
    yr = np.array([replay.year_of(l.commit_time) for l, _ in rows])
    X = np.array([stack_features(hist[l.sha], d['signals']['risk_score'], d['p']) for l, d in rows])
    comb = np.full(len(rows), np.nan)
    for Y in (2023, 2024, 2025):
        tr, te = yr <= Y - 2, yr == Y
        comb[te] = LogisticRegression(max_iter=3000).fit(X[tr], yy[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
    late = yr >= 2023
    report(f'{name} 2023-2025, with Groundhog' + ('' if w.max() == 1 else ' (sample, reweighted)'), {
        'history model': X[late, 0],
        'Groundhog verdict': [d['signals']['risk_score'] for (l, d), k in zip(rows, late) if k],
        'history + Groundhog (combined)': comb[late],
    }, yy[late], w[late])


def szz_repo(name):
    st = Store(f'data/{name}.sqlite')
    labels = st.labels(replay.ts('2021-01-01'), replay.ts('2026-01-01'))
    feats = {l.sha: f for l, f in replay._rows(st, replay.ts('2021-01-01'), replay.ts('2026-01-01'))}
    own = rolling_scores(st, range(2021, 2026), replay.ts('2000-01-01'))
    general = HybridModel.load('data/general.pkl').history
    y = np.array([l.risky for l in labels])
    report(f'{name} 2021-2025, history only (labels from blame, noisier)', {
        'random': np.random.default_rng(0).random(len(y)),
        'diff size': [feats[l.sha]['lines_changed'] for l in labels],
        'general model (never saw this repo)': general.predict([feats[l.sha] for l in labels]),
        'per-repo model': [own[l.sha] for l in labels],
    }, y)


if __name__ == '__main__':
    which = sys.argv[1:] or ['django', 'qemu', 'flask', 'pandas']
    for n in which:
        if n == 'django':
            gold_repo('Django', 'data/django.sqlite', '2015-01-01')
        elif n == 'qemu':
            gold_repo('QEMU', 'data/qemu.sqlite', '2018-01-01')
        else:
            szz_repo(n)
