# Out-of-sample: Django-trained history model applied unchanged to QEMU, vs QEMU-retrained (rolling).
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from respwn.model import RiskModel
from respwn_eval.store import Store
from respwn_eval import replay
from respwn_eval.metrics import summarize, calibration_error
q = Store('data/qemu.sqlite')
django_model = RiskModel.load('data/model.pkl')
years = [2021, 2022, 2023, 2024, 2025]
res = replay.rolling(q, years, replay.ts('2018-01-01'), kinds=('logistic', 'boosted'))
pooled = {'django': ([], []), 'diff': ([], [])}
print('| Test year | Commits (risky) | random | diff size | Django model, unchanged | QEMU-retrained logistic | QEMU-retrained boosted |')
for y in years:
    rows = replay._rows(q, replay.ts(f'{y}-01-01'), replay.ts(f'{y+1}-01-01'))
    lab = [l.risky for l, _ in rows]
    dj = django_model.predict([f for _, f in rows])
    pooled['django'][0].extend(dj); pooled['django'][1].extend(lab)
    r = res['years'][y]
    print(f"| {y} | {len(rows)} ({sum(lab)}) | {r['random']['pr_auc']:.3f} | {r['diff_size']['pr_auc']:.3f} | {summarize(dj, lab)['pr_auc']:.3f} | {r['logistic']['pr_auc']:.3f} | {r['boosted']['pr_auc']:.3f} |")
d = summarize(*pooled['django'])
print('pooled Django-unchanged', {k: round(v, 3) for k, v in d.items()}, 'CE', round(calibration_error(*pooled['django']), 3))
for k, v in res['pooled'].items(): print('pooled', k, {a: round(b, 3) for a, b in v.items()})
for y in years: print(y, 'retrained CE', round(res['years'][y]['logistic']['calibration_error'], 3))
