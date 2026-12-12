# QEMU out-of-sample: Groundhog, history and combined scores on a 4,001-patch sample (all risky 2021-25 + 2,600 safe).
# PR-AUC is reweighted to the full stream (safe patches weighted by total safe / sampled safe).
import sys, warnings, random, numpy as np; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from respwn.hybrid import HybridModel, stack_features, bucket
from respwn_eval.store import Store
from respwn_eval import llm_pilot, replay
q = Store('data/qemu.sqlite')
G = 'baseten/groundhog-1'
labels = q.labels(replay.ts('2021-01-01'), replay.ts('2026-01-01'))
n_safe_total = sum(not l.risky for l in labels)
hist = dict(q.db.execute("SELECT sha, score FROM history_scores"))
rows = [(l, llm_pilot.cached(q, l.sha, G)) for l in labels]
rows = [(l, d) for l, d in rows if d]
y = np.array([l.risky for l, _ in rows]); w = np.where(y, 1.0, n_safe_total / (~y).sum())
yr = np.array([replay.year_of(l.commit_time) for l, _ in rows])
feats = {l.sha: f for l, f in replay._rows(q, replay.ts('2021-01-01'), replay.ts('2026-01-01'))}
dj = HybridModel.load('data/hybrid.pkl')
s = {
    'diff size': [feats[l.sha]['lines_changed'] for l, _ in rows],
    'history, Django-trained (cold start)': dj.history.predict([feats[l.sha] for l, _ in rows]),
    'history, QEMU-retrained': [hist[l.sha] for l, _ in rows],
    'Groundhog verdict': [d['signals']['risk_score'] for _, d in rows],
}
s['combined, Django-trained (cold start)'] = [dj.combine(h, d['signals']['risk_score'], d['p']) for h, (_, d) in zip(s['history, Django-trained (cold start)'], rows)]
# QEMU-retrained stack, strict time: test year Y trained on years <= Y-2 (2023-2025 only)
qs = np.full(len(rows), np.nan)
for Y in (2023, 2024, 2025):
    tr, te = yr <= Y - 2, yr == Y
    X = np.array([stack_features(hist[l.sha], d['signals']['risk_score'], d['p']) for l, d in rows])
    m = LogisticRegression(max_iter=3000).fit(X[tr], y[tr], sample_weight=w[tr])
    qs[te] = m.predict_proba(X[te])[:, 1]
s['combined, QEMU-retrained'] = qs
late = yr >= 2023
print(f'sample {len(rows)} ({y.sum()} risky); full-stream base rate {y.sum() / (y.sum() + n_safe_total):.3f}')
print('| Scorer | PR-AUC 2021-25 | ROC-AUC 2021-25 | PR-AUC 2023-25 | ROC-AUC 2023-25 |')
for k, v in s.items():
    v = np.array(v, float); ok = ~np.isnan(v)
    a = f"{average_precision_score(y[ok], v[ok], sample_weight=w[ok]):.3f} | {roc_auc_score(y[ok], v[ok]):.3f}" if ok.all() else '- | -'
    m2 = late & ok
    print(f"| {k} | {a} | {average_precision_score(y[m2], v[m2], sample_weight=w[m2]):.3f} | {roc_auc_score(y[m2], v[m2]):.3f} |")
# buckets on full stream (weighted), 2023-25
for k in ('combined, Django-trained (cold start)', 'combined, QEMU-retrained'):
    v = np.array(s[k], float); b = np.array([bucket(x) for x in v[late]]); yy, ww = y[late], w[late]
    print(k, ' | '.join(f"{c}: {ww[b==c].sum()/ww.sum():.1%} of patches, {yy[b==c].sum()/yy.sum():.0%} of risky" for c in ('high', 'medium', 'low')),
          f"| mean p {np.average(v[late], weights=ww):.3f} vs actual {np.average(yy, weights=ww):.3f}")
