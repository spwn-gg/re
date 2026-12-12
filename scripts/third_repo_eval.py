# Third repos (never seen by the general model): general history model vs a per-repo rolling model.
# Labels here come from SZZ (these repos rarely name the culprit commit), so they are noisier than gold.
import sys, warnings, numpy as np; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from respwn.hybrid import HybridModel
from respwn_eval.store import Store
from respwn_eval import replay
from respwn_eval.metrics import summarize
general = HybridModel.load('data/general.pkl').history
for name in sys.argv[1:]:
    st = Store(f'data/{name}.sqlite')
    test = replay._rows(st, replay.ts('2021-01-01'), replay.ts('2026-01-01'))
    if not test:
        print(name, 'no test commits'); continue
    y = [l.risky for l, _ in test]
    g = summarize(general.predict([f for _, f in test]), y)
    r = replay.rolling(st, [2021, 2022, 2023, 2024, 2025], replay.ts('2000-01-01'), kinds=('logistic',))['pooled']
    print(f'== {name}: test 2021-2025, {len(test)} commits, {sum(y)} risky ({np.mean(y):.1%})')
    print(f"  random         PR {r['random']['pr_auc']:.3f}")
    print(f"  diff size      PR {r['diff_size']['pr_auc']:.3f} ROC {r['diff_size']['roc_auc']:.3f}")
    print(f"  general model  PR {g['pr_auc']:.3f} ROC {g['roc_auc']:.3f} top10% recall {g['recall_at_10pct']:.0%} | mean p {np.mean(general.predict([f for _, f in test])):.3f}")
    print(f"  per-repo       PR {r['logistic']['pr_auc']:.3f} ROC {r['logistic']['roc_auc']:.3f} top10% recall {r['logistic']['recall_at_10pct']:.0%}")
