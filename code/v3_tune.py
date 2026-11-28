"""Nested hyperparameter tuning of stress detectors (inner 5-fold GroupKFold on training people, AUC criterion)."""
import sys, os, warnings, itertools, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import experiments as E
w = pd.read_csv('../results/windows2.csv'); S = sorted(w.subject.unique())
FH = ['sweat_rel','d_hr','hf']; F9 = E.FALL+['hf']
name, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if name == 'XGB9':
    feats = F9; grid = [dict(max_depth=d, n_estimators=n, learning_rate=l) for d,n,l in itertools.product([2,4,6],[100,300],[0.03,0.1])]
    mk = lambda p: XGBClassifier(subsample=0.8, random_state=0, verbosity=0, **p)
elif name == 'SVM':
    feats = FH; grid = [dict(C=c, gamma=g) for c,g in itertools.product([0.1,1,10],['scale',0.1,1.0])]
    mk = lambda p: make_pipeline(StandardScaler(), SVC(class_weight='balanced', probability=True, random_state=0, **p))
elif name == 'RF':
    feats = FH; grid = [dict(min_samples_leaf=m, max_features=f) for m,f in itertools.product([1,5,20],[1,2,3])]
    mk = lambda p: RandomForestClassifier(200, class_weight='balanced', random_state=0, n_jobs=-1, **p)
def fit(m, X, y):
    if name == 'XGB9': cw = len(y)/(2*np.bincount(y)); m.fit(X, y, sample_weight=cw[y])
    else: m.fit(X, y)
    return m
def score(m, X):
    return m.decision_function(X) if name=='SVM' and hasattr(m,'decision_function') else m.predict_proba(X)[:,1]
outs = []; chosen = []
for s in S[a:b]:
    tr = w[(w.subject!=s)&(w.session=='STRESS')]; y = (tr.label=='stress').astype(int).values; g = tr.subject.values
    best, bp = -1, None
    for p in grid:
        aucs = []
        for i, j in GroupKFold(5).split(tr, y, g):
            m = mk(p) if name!='SVM' else make_pipeline(StandardScaler(), SVC(class_weight='balanced', random_state=0, **p))
            fit(m, tr[feats].iloc[i], y[i]); aucs.append(roc_auc_score(y[j], score(m, tr[feats].iloc[j])))
        if np.mean(aucs) > best: best, bp = np.mean(aucs), p
    m = fit(mk(bp), tr[feats], y); te = w[w.subject==s]
    outs.append(te[['session','folder','subject','stage','label','level','rating','t','hf']].assign(stress_score=m.predict_proba(te[feats])[:,1])); chosen.append(dict(subject=s, **bp))
pd.concat(outs).to_csv(f'../results/v2/tuned_{name}_{a}.csv', index=False); pd.DataFrame(chosen).to_csv(f'../results/v2/tuned_{name}_{a}_params.csv', index=False)
print(name, a, b, 'done')
