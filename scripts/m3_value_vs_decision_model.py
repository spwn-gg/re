# Quantify what the project adds over a decision model alone (Groundhog), 2023-2025, strict time.
import sys, numpy as np
sys.path.insert(0, 'src')
from respwn_eval.store import Store
from respwn_eval import llm_pilot, replay
from respwn_eval.metrics import summarize, calibration_error, average_precision, recall_at_top
from respwn.hybrid import stack_features, bucket
from sklearn.linear_model import LogisticRegression

st = Store('data/django.sqlite')
G = 'baseten/groundhog-1'
hist = dict(st.db.execute("SELECT sha, score FROM history_scores"))
labels = st.labels(replay.ts('2021-01-01'), replay.ts('2026-01-01'))
rows = [(l, llm_pilot.cached(st, l.sha, G)) for l in labels]
rows = [(l, d) for l, d in rows if d]
yr = lambda l: replay.year_of(l.commit_time)
H, GV, GP, HY, Y = [], [], [], [], []
for year in (2023, 2024, 2025):
    tr = [(l, d) for l, d in rows if yr(l) <= year - 2]
    te = [(l, d) for l, d in rows if yr(l) == year]
    m = LogisticRegression(max_iter=3000).fit(
        [stack_features(hist[l.sha], d['signals']['risk_score'], d['p']) for l, d in tr], [l.risky for l, _ in tr])
    HY += m.predict_proba([stack_features(hist[l.sha], d['signals']['risk_score'], d['p']) for l, d in te])[:, 1].tolist()
    # Groundhog alone, calibrated on the same closed years (fair: gives it calibration too)
    c = LogisticRegression().fit([[d['signals']['risk_score'], d['p']] for l, d in tr], [l.risky for l, _ in tr])
    GP += c.predict_proba([[d['signals']['risk_score'], d['p']] for l, d in te])[:, 1].tolist()
    GV += [d['signals']['risk_score'] for _, d in te]
    H += [hist[l.sha] for l, _ in te]
    Y += [l.risky for l, _ in te]
H, GV, GP, HY, Y = map(np.array, (H, GV, GP, HY, Y))
raw_p = np.array([d['p'] for l, d in rows if yr(l) >= 2023])
n, pos = len(Y), Y.sum()
print(f'commits {n}, risky {pos} ({pos/n:.1%})')
for name, s in [('history', H), ('Groundhog verdict', GV), ('Groundhog, calibrated', GP), ('history + Groundhog', HY)]:
    r = summarize(s.tolist(), Y.tolist())
    print(f'{name:24} PR-AUC {r["pr_auc"]:.3f}  ROC {r["roc_auc"]:.3f}  top10% recall {r["recall_at_10pct"]:.1%}')
print(f'calibration error: Groundhog raw p {calibration_error(raw_p.tolist(), Y.tolist()):.3f}, '
      f'Groundhog calibrated {calibration_error(GP.tolist(), Y.tolist()):.3f}, hybrid {calibration_error(HY.tolist(), Y.tolist()):.3f}')
print(f'Groundhog raw p mean {raw_p.mean():.3f} vs actual rate {Y.mean():.3f}')
# paired bootstrap of differences
rng = np.random.default_rng(0)
d_ap, d_r10 = [], []
for _ in range(2000):
    i = rng.integers(0, n, n)
    if Y[i].sum() == 0: continue
    d_ap.append(average_precision(HY[i].tolist(), Y[i].tolist()) - average_precision(GV[i].tolist(), Y[i].tolist()))
    d_r10.append(recall_at_top(HY[i].tolist(), Y[i].tolist()) - recall_at_top(GV[i].tolist(), Y[i].tolist()))
for nm, d in [('PR-AUC', d_ap), ('top10% recall', d_r10)]:
    d = np.array(d); print(f'hybrid - Groundhog {nm}: mean {d.mean():+.3f}, 95% CI [{np.quantile(d,.025):+.3f}, {np.quantile(d,.975):+.3f}], P(>0) {np.mean(d>0):.0%}')
# equal review budgets
for share in (0.05, 0.10, 0.20):
    k = int(round(share * n))
    for nm, s in [('Groundhog', GV), ('hybrid', HY)]:
        top = np.argsort(-s, kind='stable')[:k]
        print(f'review top {share:.0%} ({k} commits): {nm:9} catches {Y[top].sum()}/{pos} risky ({Y[top].sum()/pos:.0%}), precision {Y[top].mean():.1%}')
# buckets as shipped
for nm, b in [('Groundhog own verdict', np.array([d['risk'] for l, d in rows if yr(l) >= 2023])),
              ('hybrid 15%/5%', np.array([bucket(p) for p in HY])),
              ('Groundhog calibrated 15%/5%', np.array([bucket(p) for p in GP]))]:
    print(nm, ' | '.join(f'{x}: {np.mean(b==x):.1%} of commits, {Y[b==x].sum()}/{pos} risky, rate {Y[b==x].mean() if (b==x).any() else 0:.1%}' for x in ('high', 'medium', 'low')))
