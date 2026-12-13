# flask and pandas (labels from git blame, never seen in training): history model and Groundhog.
# Out-of-time throughout: history year Y trained on windows closed before Y; repo stack year Y on years <= Y-2.
import sys, warnings, numpy as np; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
from respwn.hybrid import HybridModel
from respwn_eval import fasttrack, llm_pilot, replay
from respwn_eval.metrics import summarize
from respwn_eval.store import Store

G = 'baseten/groundhog-1'
general = HybridModel.load('data/general.pkl')
for name in sys.argv[1:] or ['flask', 'pandas']:
    st = Store(f'data/{name}.sqlite'); llm_pilot.init(st)
    labels = st.labels(replay.ts('2021-01-01'), replay.ts('2026-01-01'))
    feats = {l.sha: f for l, f in replay._rows(st, replay.ts('2021-01-01'), replay.ts('2026-01-01'))}
    hist = fasttrack.rolling_history_scores(st, range(2016, 2026), replay.ts('2000-01-01'))
    llm = {l.sha: llm_pilot.cached(st, l.sha, G) for l in labels}
    rows = [l for l in labels if llm[l.sha] and l.sha in hist]
    y = [l.risky for l in rows]
    gen_h = general.history.predict([feats[l.sha] for l in rows])
    comb_general = [general.combine(h, llm[l.sha]['signals']['risk_score'], llm[l.sha]['p']) for h, l in zip(gen_h, rows)]
    comb_repo = fasttrack.rolling_combined_scores([(l, hist[l.sha], llm[l.sha], 1.0) for l in rows])
    late = [l for l in rows if l.sha in comb_repo]
    s = lambda sc, ys: summarize(list(sc), list(ys))
    print(f'== {name}: {len(rows)}/{len(labels)} test commits with Groundhog, {sum(y)} risky ({np.mean(y):.1%})')
    out = {
        'random': s(np.random.default_rng(0).random(len(rows)), y),
        'diff size': s([feats[l.sha]['lines_changed'] for l in rows], y),
        'history, general model': s(gen_h, y),
        'history, per-repo': s([hist[l.sha] for l in rows], y),
        'Groundhog verdict': s([llm[l.sha]['signals']['risk_score'] for l in rows], y),
        'general history + Groundhog (general stack)': s(comb_general, y),
        'per-repo history + Groundhog (general stack)': s([general.combine(hist[l.sha], llm[l.sha]['signals']['risk_score'], llm[l.sha]['p']) for l in rows], y),
    }
    for k, v in out.items():
        print(f'  2021-25 {k:45s} PR {v["pr_auc"]:.3f} ROC {v["roc_auc"]:.3f} top10% {v["recall_at_10pct"]:.0%}')
    yl = [l.risky for l in late]
    for k, v in {'history, per-repo': s([hist[l.sha] for l in late], yl),
                 'Groundhog verdict': s([llm[l.sha]['signals']['risk_score'] for l in late], yl),
                 'per-repo history + Groundhog (repo stack)': s([comb_repo[l.sha] for l in late], yl)}.items():
        print(f'  2023-25 {k:45s} PR {v["pr_auc"]:.3f} ROC {v["roc_auc"]:.3f}  ({len(late)} commits, {sum(yl)} risky)')
    print(f'  Groundhog cost: ${sum(llm[l.sha].get("cost", 0) for l in rows):.2f}')
