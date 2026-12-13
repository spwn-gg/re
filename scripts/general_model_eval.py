# General model (any repo) evaluation: leave-one-repo-out, and how many labels a repo needs before retraining wins.
import sys, warnings, numpy as np; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from respwn.model import RiskModel
from respwn.history import model_features
from respwn.hybrid import stack_features
from respwn_eval.store import Store
from respwn_eval import replay, llm_pilot
from respwn_eval.metrics import calibration_error
ts = replay.ts
R = {'django': (Store('data/django.sqlite'), '2015-01-01'), 'qemu': (Store('data/qemu.sqlite'), '2018-01-01')}
G = 'baseten/groundhog-1'
def rows(name, a, b): return replay._rows(R[name][0], ts(a), ts(b))
names = model_features(rows('django', '2020-01-01', '2020-02-01')[0][1])
def fit(rs): return RiskModel('logistic', names).fit([f for _, f in rs], [l.risky for l, _ in rs])
test = {n: rows(n, '2021-01-01', '2026-01-01') for n in R}
train_all = {n: rows(n, R[n][1], '2026-01-01') for n in R}
def score(m, rs):
    p = np.array(m.predict([f for _, f in rs])); y = np.array([l.risky for l, _ in rs])
    return average_precision_score(y, p), roc_auc_score(y, p), calibration_error(p.tolist(), y.tolist()), p.mean(), y.mean()
print('== history only, test 2021-2025 (full stream)')
for tgt in R:
    src = [n for n in R if n != tgt][0]
    oot = dict(R[tgt][0].db.execute('SELECT sha, score FROM history_scores'))
    y = np.array([l.risky for l, _ in test[tgt]]); p = np.array([oot[l.sha] for l, _ in test[tgt]])
    print(f'{tgt}: trained on {src} only  PR {score(fit(train_all[src]), test[tgt])[0]:.3f} ROC {score(fit(train_all[src]), test[tgt])[1]:.3f} CE {score(fit(train_all[src]), test[tgt])[2]:.3f}'
          f' | own-repo rolling PR {average_precision_score(y, p):.3f} ROC {roc_auc_score(y, p):.3f}')
# labels needed: QEMU repo-only model trained on the most recent window before 2020-01-01 holding N risky patches
print('== labels needed (QEMU, history only, test 2021-2025)')
qpre = rows('qemu', '2014-01-01', '2020-01-01')
gen = fit(train_all['django'])
print(f'  general (Django-trained): PR {score(gen, test["qemu"])[0]:.3f}')
for N in (25, 50, 100, 200, 400):
    k, acc = len(qpre), 0
    while k > 0 and acc < N:
        k -= 1; acc += qpre[k][0].risky
    sub = qpre[k:]
    own = fit(sub)
    pooled = RiskModel('logistic', names).fit([f for _, f in train_all['django'] + sub],
                                              [l.risky for l, _ in train_all['django'] + sub])
    print(f'  N={N:3} risky ({len(sub):5} patches): repo-only PR {score(own, test["qemu"])[0]:.3f} | general+repo pooled PR {score(pooled, test["qemu"])[0]:.3f}')
# cold start with Groundhog: stack trained on the other repo, applied to the target
print('== cold start with Groundhog (stack trained on the other repo), test 2023-2025')
for tgt in R:
    src = [n for n in R if n != tgt][0]
    s_store, t_store = R[src][0], R[tgt][0]
    s_oot = dict(s_store.db.execute('SELECT sha, score FROM history_scores'))
    srows = [(l, llm_pilot.cached(s_store, l.sha, G)) for l in s_store.labels(ts('2021-01-01'), ts('2026-01-01'))]
    srows = [(l, d) for l, d in srows if d and l.sha in s_oot]
    sy = np.array([l.risky for l, _ in srows])
    sw = np.where(sy, 1.0, (sum(not l.risky for l in s_store.labels(ts('2021-01-01'), ts('2026-01-01')))) / max(1, (~sy).sum()))
    stack = LogisticRegression(max_iter=3000).fit([stack_features(s_oot[l.sha], d['signals']['risk_score'], d['p']) for l, d in srows], sy, sample_weight=sw)
    gm = fit(train_all[src])
    tl = t_store.labels(ts('2023-01-01'), ts('2026-01-01'))
    trows = [(l, llm_pilot.cached(t_store, l.sha, G)) for l in tl]
    trows = [(l, d) for l, d in trows if d]
    feats = {l.sha: f for l, f in rows(tgt, '2023-01-01', '2026-01-01')}
    ty = np.array([l.risky for l, _ in trows]); tw = np.where(ty, 1.0, sum(not l.risky for l in tl) / max(1, (~ty).sum()))
    hp = gm.predict([feats[l.sha] for l, _ in trows])
    comb = stack.predict_proba([stack_features(h, d['signals']['risk_score'], d['p']) for h, (_, d) in zip(hp, trows)])[:, 1]
    gv = [d['signals']['risk_score'] for _, d in trows]
    print(f'{tgt}: Groundhog alone PR {average_precision_score(ty, gv, sample_weight=tw):.3f} | general history PR {average_precision_score(ty, hp, sample_weight=tw):.3f}'
          f' | general combined PR {average_precision_score(ty, comb, sample_weight=tw):.3f} ROC {roc_auc_score(ty, comb):.3f}'
          f' | mean p {np.average(comb, weights=tw):.3f} vs actual {np.average(ty, weights=tw):.3f}')
