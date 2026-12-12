# Can a model trained on one repo work on another with no labels? Django -> QEMU.
import sys, warnings, math, numpy as np; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from respwn.model import RiskModel, transform
from respwn.history import model_features
from respwn_eval.store import Store
from respwn_eval import replay
from respwn_eval.metrics import summarize, calibration_error
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
d, q = Store('data/django.sqlite'), Store('data/qemu.sqlite')
drows = replay._rows(d, replay.ts('2015-01-01'), replay.ts('2025-01-01'))
qtest = replay._rows(q, replay.ts('2021-01-01'), replay.ts('2026-01-01'))
qref = replay._rows(q, replay.ts('2019-01-01'), replay.ts('2021-01-01'))   # unlabelled reference window (labels not used)
names = model_features(drows[0][1])
generic = [n for n in names if n not in ('is_fix', 'is_refs')]
yq = [l.risky for l, _ in qtest]
def fit_eval(feat, per_repo_scale):
    Xd = np.array([transform(f, feat) for _, f in drows]); yd = [l.risky for l, _ in drows]
    Xq = np.array([transform(f, feat) for _, f in qtest])
    if per_repo_scale:
        sd = StandardScaler().fit(Xd); sq = StandardScaler().fit(np.array([transform(f, feat) for _, f in qref]))
        Xd, Xq = sd.transform(Xd), sq.transform(Xq)
    m = LogisticRegression(max_iter=3000).fit(Xd, yd)
    p = m.predict_proba(Xq)[:, 1]
    r = summarize(p.tolist(), yq)
    return r, calibration_error(p.tolist(), yq), p
for label, feat, prs in [('Django features, Django scaling', names, False),
                         ('generic features (no "Fixed #")', generic, False),
                         ('generic + per-repo scaling (no labels)', generic, True)]:
    r, ce, p = fit_eval(feat, prs)
    print(f"{label:42} PR {r['pr_auc']:.3f} ROC {r['roc_auc']:.3f} R10 {r['recall_at_10pct']:.2f} CE {ce:.3f} mean p {p.mean():.3f} vs rate {np.mean(yq):.3f}")
