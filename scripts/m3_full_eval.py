# Milestone 3 report: Groundhog on the full 2021-2025 test stream (reads cached results only).
import sys,json,numpy as np; sys.path.insert(0,'src')
from respwn_eval.store import Store
from respwn_eval import llm_pilot, replay
from respwn_eval.metrics import summarize, calibration_error
from respwn import llm, history
from sklearn.linear_model import LogisticRegression
st=Store('data/django.sqlite')
M='baseten/groundhog-1'
hist=dict(st.db.execute("SELECT sha, score FROM history_scores"))
labels=st.labels(replay.ts('2021-01-01'),replay.ts('2026-01-01'))
rows=[(l,llm_pilot.cached(st,l.sha,M)) for l in labels]; rows=[(l,d) for l,d in rows if d]
yr=lambda l: replay.year_of(l.commit_time)
lg=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
def feats(l,d,kind):
    base=[lg(hist[l.sha])]
    j=[d['signals']['risk_score'], lg(d['p'])]
    s=[d['signals'][k] for k in llm.SIGNALS]
    return {'hybrid':base+j+s,'judge+signals':j+s,'history+judge':base+j}[kind]
out={'pooled':{},'years':{},'hybrid_years':{}}
y_all=[l.risky for l,_ in rows]
size=[st.get_features(l.sha,'history',history.VERSION)['lines_changed'] for l,_ in rows]
out['pooled']['diff size']=summarize(size,y_all)
out['pooled']['history model']=summarize([hist[l.sha] for l,_ in rows],y_all)
out['pooled']['Groundhog needs-fix p']=summarize([d['p'] for _,d in rows],y_all)
out['pooled']['Groundhog low/med/high']=summarize([d['signals']['risk_score'] for _,d in rows],y_all)
for Y in range(2021,2026):
    rr=[(l,d) for l,d in rows if yr(l)==Y]; yy=[l.risky for l,_ in rr]
    out['years'][Y]={'n':len(rr),'risky':sum(yy),'history':summarize([hist[l.sha] for l,_ in rr],yy)['pr_auc'],'groundhog':summarize([d['signals']['risk_score'] for _,d in rr],yy)['pr_auc']}
# strict-time stacking: train on years whose label window closed before Y
for kind in ('history+judge','hybrid'):
    ps=[];ys=[];hs=[];gs=[]
    for Y in (2023,2024,2025):
        tr=[(l,d) for l,d in rows if yr(l)<=Y-2]; te=[(l,d) for l,d in rows if yr(l)==Y]
        m=LogisticRegression(max_iter=3000).fit(np.array([feats(l,d,kind) for l,d in tr]),[l.risky for l,_ in tr])
        p=m.predict_proba(np.array([feats(l,d,kind) for l,d in te]))[:,1]
        ps+=p.tolist(); ys+=[l.risky for l,_ in te]; hs+=[hist[l.sha] for l,_ in te]; gs+=[d['signals']['risk_score'] for _,d in te]
    out['hybrid_years'][kind]=summarize(ps,ys)|{'calibration_error':calibration_error(ps,ys)}
out['hybrid_years']['history model']=summarize(hs,ys)|{'calibration_error':calibration_error(hs,ys)}
out['hybrid_years']['Groundhog low/med/high']=summarize(gs,ys)
# buckets: Groundhog's own verdict
b={}
for k in ('low','medium','high'):
    sel=[l.risky for l,d in rows if d['risk']==k]; b[k]={'n':len(sel),'risky':sum(sel),'rate':round(sum(sel)/len(sel),4) if sel else None}
out['groundhog_buckets']=b
json.dump(out,open('/tmp/full_eval.json','w'),indent=1,default=str)
for sec in ('pooled','hybrid_years'):
    print('==',sec)
    for k,v in out[sec].items(): print(f"  {k:28} PR {v['pr_auc']:.3f} ROC {v['roc_auc']:.3f} R10 {v['recall_at_10pct']:.2f}" + (f" CE {v['calibration_error']:.3f}" if 'calibration_error' in v else ''))
print(out['years']); print(b); print(len(rows), sum(y_all))
# bucket options on 2023-25 for history+judge
ps=[];ys=[];gb=[]
for Y in (2023,2024,2025):
    tr=[(l,d) for l,d in rows if yr(l)<=Y-2]; te=[(l,d) for l,d in rows if yr(l)==Y]
    m=LogisticRegression(max_iter=3000).fit(np.array([feats(l,d,'history+judge') for l,d in tr]),[l.risky for l,_ in tr])
    ps+=m.predict_proba(np.array([feats(l,d,'history+judge') for l,d in te]))[:,1].tolist(); ys+=[l.risky for l,_ in te]; gb+=[d['risk'] for _,d in te]
ps=np.array(ps); ys=np.array(ys)
def rep(name, bucket):
    tot=ys.sum(); s=[]
    for b in ('low','medium','high'):
        m=bucket==b; s.append(f"{b}: {m.mean():.0%} of commits, {ys[m].sum()/tot:.0%} of risky, rate {ys[m].mean() if m.any() else 0:.1%}")
    print(name,' | '.join(s))
rep('groundhog own', np.array(gb))
order=np.argsort(-ps); rank=np.empty(len(ps)); rank[order]=np.arange(len(ps))/len(ps)
rep('hybrid top5/next15', np.where(rank<0.05,'high',np.where(rank<0.20,'medium','low')))
rep('hybrid top10/next20', np.where(rank<0.10,'high',np.where(rank<0.30,'medium','low')))
rep('hybrid p>=15%/p>=5%', np.where(ps>=0.15,'high',np.where(ps>=0.05,'medium','low')))
