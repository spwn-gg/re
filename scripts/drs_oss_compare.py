# re vs DRS-OSS on one ApacheJIT project, with ApacheJIT's labels and DRS-OSS's test window.
#
# DRS-OSS (arXiv 2511.21964; code github.com/Ali-Sayed-Salehi/jit-dp-llm) pools all ApacheJIT projects,
# sorts by author date and splits 80/10/10. Its released model is trained on "apachejit_small"
# (ApacheJIT train + test_small); that test slice minus apache/hadoop (labelled all-clean) is 19.8% risky,
# matching the 19.2% implied by DRS-OSS's own precision, recall and accuracy. "total" uses all of ApacheJIT.
#
#   git clone https://github.com/harsh8398/apachejit bench/apachejit
#   git clone https://github.com/apache/kafka bench/kafka && git -C bench/kafka remote set-url --push origin no-push://disabled
#   python scripts/drs_oss_compare.py kafka small      # with OPENROUTER_API_KEY set, adds Groundhog (~$0.07)
import os, sys, subprocess, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from respwn.history import model_features
from respwn.hybrid import HybridModel
from respwn.model import RiskModel
from respwn_eval import llm_pilot, replay
from respwn_eval.labels import Label
from respwn_eval.metrics import average_precision, recall_at_top, roc_auc
from respwn_eval.store import Store

proj, setup = sys.argv[1], sys.argv[2]
AJ, REPO, G = Path('bench/apachejit/dataset'), Path(f'bench/{proj}'), 'baseten/groundhog-1'
if setup == 'small':
    data = pd.concat([pd.read_csv(AJ / 'apachejit_train.csv'), pd.read_csv(AJ / 'apachejit_test_small.csv')])
else:
    data = pd.read_csv(AJ / 'apachejit_total.csv')
srt = data.sort_values('author_date').reset_index(drop=True)
VAL0, TEST0 = int(srt.author_date.iloc[int(.8 * len(srt))]), int(srt.author_date.iloc[int(.9 * len(srt))])
data = data.drop_duplicates('commit_id')

st = Store(f'data/{proj}_ajit_{setup}.sqlite'); llm_pilot.init(st)
if not st.labels():
    d = data[data.project == f'apache/{proj}']
    fp = set(subprocess.run(['git', '-C', str(REPO), 'rev-list', '--first-parent', 'HEAD'],
                            capture_output=True, text=True).stdout.split())
    print(f'{len(d)} ApacheJIT commits, {d.commit_id.isin(fp).sum()} on the first-parent line')
    st.save_labels([Label(r.commit_id, int(r.author_date), bool(r.buggy), ())
                    for r in d[d.commit_id.isin(fp)].itertuples()], 0)
    replay.extract_history(REPO, st, merges='first-parent')
if os.environ.get('OPENROUTER_API_KEY'):
    print(llm_pilot.run(st, REPO, G, st.labels(VAL0, None), budget_usd=1.0, project=f'apache/{proj}'))

rows = replay._rows(st, 0, 2**40)
tr = [r for r in rows if r[0].commit_time < VAL0]
va = [r for r in rows if VAL0 <= r[0].commit_time < TEST0]
te = [r for r in rows if r[0].commit_time >= TEST0]
y = lambda rs: [l.risky for l, _ in rs]
aj = data.set_index('commit_id')
KAMEI = ['la', 'ld', 'nf', 'nd', 'ns', 'ent', 'ndev', 'age', 'nuc', 'aexp', 'arexp', 'asexp']
kam = lambda rs: [{k: float(aj.loc[l.sha, k]) for k in KAMEI} for l, _ in rs]


def f1(s, ys, t):
    p = [x >= t for x in s]
    tp = sum(a and b for a, b in zip(p, ys))
    fp = sum(a and not b for a, b in zip(p, ys))
    fn = sum(b and not a for a, b in zip(p, ys))
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    return (2 * P * R / (P + R) if P + R else 0), P, R, sum(a == b for a, b in zip(p, ys)) / len(ys)


def metrics(sv, yv, sc, yt):
    t = max(sorted(set(sv)), key=lambda t: f1(sv, yv, t)[0])  # best-F1 threshold on validation, as DRS-OSS
    F, P, R, A = f1(sc, yt, t)
    return dict(roc=roc_auc(sc, yt), pr=average_precision(sc, yt), f1=F, prec=P, rec=R, acc=A,
                r5=recall_at_top(sc, yt, .05), r10=recall_at_top(sc, yt, .10), r30=recall_at_top(sc, yt, .30))


out = {}
m = RiskModel('logistic', model_features(tr[0][1])).fit([f for _, f in tr], y(tr))
hv, ht = m.predict([f for _, f in va]), m.predict([f for _, f in te])
out['re history model'] = metrics(hv, y(va), ht, y(te))
km = RiskModel('logistic', KAMEI).fit(kam(tr), y(tr))
out['Kamei logistic (ApacheJIT metrics)'] = metrics(km.predict(kam(va)), y(va), km.predict(kam(te)), y(te))
out['diff size'] = metrics([f['lines_changed'] for _, f in va], y(va), [f['lines_changed'] for _, f in te], y(te))
llm = {l.sha: llm_pilot.cached(st, l.sha, G) for l, _ in va + te}
scores = {'history': ht}
if all(llm[l.sha] for l, _ in te):
    vv = [r for r in va if llm[r[0].sha]]
    hvv = m.predict([f for _, f in vv])
    gv = lambda rs: [llm[l.sha]['signals']['risk_score'] for l, _ in rs]
    out['Groundhog verdict alone'] = metrics(gv(vv), y(vv), gv(te), y(te))
    # stack fitted on the validation window, which the history model never saw
    hm = HybridModel(m).fit_stack(hvv, gv(vv), [llm[l.sha]['p'] for l, _ in vv], y(vv))
    comb = lambda hs, rs: [hm.combine(h, llm[l.sha]['signals']['risk_score'], llm[l.sha]['p']) for h, (l, _) in zip(hs, rs)]
    out['re history + Groundhog'] = metrics(comb(hvv, vv), y(vv), comb(ht, te), y(te))
    scores['history + Groundhog'] = comb(ht, te)
print(f'{proj} ({setup}): train {len(tr)} ({np.mean(y(tr)):.0%} risky), val {len(va)} ({np.mean(y(va)):.0%}), '
      f'test {len(te)} ({np.mean(y(te)):.0%})')
print(f"{'model':36s}   ROC     PR     F1   Prec    Rec    Acc   R@5%  R@10%  R@30%")
for k, v in out.items():
    print(f'{k:36s} ' + ' '.join(f'{v[x]:6.3f}' for x in ['roc', 'pr', 'f1', 'prec', 'rec', 'acc', 'r5', 'r10', 'r30']))
rng, yt = np.random.default_rng(1), np.array(y(te))
for name, sc in scores.items():
    sc, bs = np.array(sc), []
    for _ in range(1000):
        i = rng.integers(0, len(yt), len(yt))
        if yt[i].min() != yt[i].max():
            bs.append(roc_auc(list(sc[i]), list(yt[i])))
    print(f'  test ROC 95% bootstrap CI, {name}: {np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f}')
