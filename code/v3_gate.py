"""Strong baseline: black-box stress detector gated by the same vibration knowledge (LOSO anchors)."""
import numpy as np, pandas as pd, fis
from sklearn.metrics import roc_auc_score
V='../results/v2'; w = pd.read_csv('../results/windows2.csv')
anc = {}
for s in w.subject.unique():
    tr = w[w.subject!=s]
    anc[s] = sorted([tr.loc[tr.label.isin(['rest','stress']),'hf'].median(), tr.loc[tr.label=='aerobic','hf'].median(), tr.loc[tr.label=='anaerobic','hf'].median()])
def summ(o, name):
    ex = o.label.isin(['aerobic','anaerobic']); q = o[o.label.isin(['rest','stress'])]; st = o.stress_score>=.5
    thr = np.quantile(o.loc[o.label=='rest','stress_score'], .9); s10 = o.stress_score>=thr
    print(f"{name:22s} misfire {100*st[ex].mean():5.1f} sens {100*st[o.label=='stress'].mean():5.1f} restFA {100*st[o.label=='rest'].mean():5.1f} AUC {roc_auc_score(q.label=='stress', q.stress_score):.3f} | @10%FA sens {100*s10[o.label=='stress'].mean():.1f} mis {100*s10[ex].mean():.1f}")
for k in ['XGB9','RF','SVM','kNN','LR','MLP']:
    o = pd.read_csv(f'{V}/pred_{k}.csv')
    lowmu = np.array([fis.partition(np.array([h]), anc[s])['Low'][0] for h, s in zip(o.hf, o.subject)])
    hard = o.assign(stress_score=np.where(lowmu>=0.5, o.stress_score, 0.0)); soft = o.assign(stress_score=o.stress_score*lowmu)
    hard.to_csv(f'{V}/gate_hard_{k}.csv', index=False); soft.to_csv(f'{V}/gate_soft_{k}.csv', index=False)
    summ(o, k); summ(hard, k+' +hard gate'); summ(soft, k+' +soft gate')
summ(pd.read_csv(f'{V}/pred_Fuzzy_vibration.csv'), 'Fuzzy (ours)')
