# How much of a pooled ApacheJIT ROC-AUC comes from knowing the project? DRS-OSS's split, no LLM, no git.
#   python scripts/drs_oss_pooled.py            # ApacheJIT small (DRS-OSS's released model)
#   python scripts/drs_oss_pooled.py nohadoop   # without apache/hadoop, whose labels are all clean
import sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
warnings.filterwarnings('ignore')
AJ = 'bench/apachejit/dataset/'
d = pd.concat([pd.read_csv(AJ + 'apachejit_train.csv'), pd.read_csv(AJ + 'apachejit_test_small.csv')])
if 'nohadoop' in sys.argv:
    d = d[d.project != 'apache/hadoop']
d = d.sort_values('author_date').reset_index(drop=True)
n = len(d); tr, te = d.iloc[:int(.8 * n)], d.iloc[int(.9 * n):]
K = ['la', 'ld', 'nf', 'nd', 'ns', 'ent', 'ndev', 'age', 'nuc', 'aexp', 'arexp', 'asexp']
X = lambda x: np.log1p(x[K].clip(lower=0))
oh = lambda x: pd.get_dummies(x.project).reindex(columns=sorted(d.project.unique()), fill_value=0)
Z = lambda x: pd.concat([X(x), oh(x)], axis=1).values.astype(float)
print(f'test {len(te)} commits, {te.buggy.mean():.1%} risky')
prior = te.project.map(tr.groupby('project').buggy.mean()).fillna(tr.buggy.mean())
print(f'project identity only        ROC {roc_auc_score(te.buggy, prior):.3f}')
s = LogisticRegression(max_iter=3000).fit(X(tr), tr.buggy).predict_proba(X(te))[:, 1]
print(f'Kamei logistic               ROC {roc_auc_score(te.buggy, s):.3f}')
s2 = LogisticRegression(max_iter=3000).fit(Z(tr), tr.buggy).predict_proba(Z(te))[:, 1]
print(f'Kamei logistic + project     ROC {roc_auc_score(te.buggy, s2):.3f}  PR {average_precision_score(te.buggy, s2):.3f}')
t = te.assign(s=s2)
print('  within-project ROC:', {p.split('/')[1]: round(roc_auc_score(g.buggy, g.s), 3)
                                for p, g in t.groupby('project') if g.buggy.nunique() == 2 and len(g) > 100})
