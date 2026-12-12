import sys,numpy as np; sys.path.insert(0,'src')
from respwn_eval.store import Store
from respwn_eval import llm_pilot, replay
from respwn_eval.metrics import summarize, calibration_error
from sklearn.linear_model import LogisticRegression
st=Store('data/django.sqlite')
G,J='baseten/groundhog-1','typesafe/jev-1.14'
hist=dict(st.db.execute("SELECT sha, score FROM history_scores"))
labels=st.labels(replay.ts('2021-01-01'),replay.ts('2026-01-01'))
rows=[(l,llm_pilot.cached(st,l.sha,G),llm_pilot.cached(st,l.sha,J)) for l in labels]; rows=[r for r in rows if r[1] and r[2]]
yr=lambda l: replay.year_of(l.commit_time)
lg=lambda p: float(np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))))
y=[l.risky for l,_,_ in rows]
def show(n,s,yy=y):
    r=summarize(s,yy); print(f"  {n:34} PR {r['pr_auc']:.3f} ROC {r['roc_auc']:.3f} R10 {r['recall_at_10pct']:.2f}")
print('== full 2021-25',len(rows),sum(y))
show('history',[hist[l.sha] for l,_,_ in rows])
show('Groundhog verdict',[g['signals']['risk_score'] for _,g,_ in rows])
show('Jev verdict',[j['signals']['risk_score'] for _,_,j in rows])
show('Jev needs-fix p',[j['p'] for _,_,j in rows])
show('avg rank G+J',list(np.argsort(np.argsort([g['signals']['risk_score'] for _,g,_ in rows]))+np.argsort(np.argsort([j['signals']['risk_score'] for _,_,j in rows]))))
for Y in range(2021,2026):
    rr=[r for r in rows if yr(r[0])==Y]; yy=[l.risky for l,_,_ in rr]
    print(Y, 'hist',round(summarize([hist[l.sha] for l,_,_ in rr],yy)['pr_auc'],3),'G',round(summarize([g['signals']['risk_score'] for _,g,_ in rr],yy)['pr_auc'],3),'J',round(summarize([j['signals']['risk_score'] for _,_,j in rr],yy)['pr_auc'],3))
F={'history+G':lambda l,g,j:[lg(hist[l.sha]),g['signals']['risk_score'],lg(g['p'])],
   'history+J':lambda l,g,j:[lg(hist[l.sha]),j['signals']['risk_score'],lg(j['p'])],
   'history+G+J':lambda l,g,j:[lg(hist[l.sha]),g['signals']['risk_score'],lg(g['p']),j['signals']['risk_score'],lg(j['p'])]}
print('== combined, 2023-25 strict time')
for name,f in F.items():
    ps=[];ys=[]
    for Y in (2023,2024,2025):
        tr=[r for r in rows if yr(r[0])<=Y-2]; te=[r for r in rows if yr(r[0])==Y]
        m=LogisticRegression(max_iter=3000).fit([f(*r) for r in tr],[r[0].risky for r in tr])
        ps+=m.predict_proba([f(*r) for r in te])[:,1].tolist(); ys+=[r[0].risky for r in te]
    r=summarize(ps,ys); print(f"  {name:34} PR {r['pr_auc']:.3f} ROC {r['roc_auc']:.3f} R10 {r['recall_at_10pct']:.2f} CE {calibration_error(ps,ys):.3f}")
b={}
for k in ('low','medium','high'):
    sel=[l.risky for l,_,j in rows if j['risk']==k]; print('Jev bucket',k,len(sel),sum(sel))
