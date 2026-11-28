import glob, numpy as np, pandas as pd, fis
from sklearn.metrics import roc_auc_score
V='../results/v2'; w = pd.read_csv('../results/windows2.csv')
anc = {s: sorted([w[w.subject!=s].pipe(lambda t: t.loc[t.label.isin(['rest','stress']),'hf'].median()), w[(w.subject!=s)&(w.label=='aerobic')].hf.median(), w[(w.subject!=s)&(w.label=='anaerobic')].hf.median()]) for s in w.subject.unique()}
def summ(o, name):
    ex = o.label.isin(['aerobic','anaerobic']); q = o[o.label.isin(['rest','stress'])]; st = o.stress_score>=.5
    thr = np.quantile(o.loc[o.label=='rest','stress_score'], .9); s10 = o.stress_score>=thr
    r = dict(model=name, misfire=100*st[ex].mean(), sens=100*st[o.label=='stress'].mean(), rest_fa=100*st[o.label=='rest'].mean(), auc=roc_auc_score(q.label=='stress', q.stress_score),
             sens10=100*s10[o.label=='stress'].mean(), mis10=100*s10[ex].mean()); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()}); return r
rows=[]
for k in ['XGB9','SVM','RF']:
    o = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{V}/tuned_{k}_*.csv')) if not f.endswith('params.csv')])
    assert o.subject.nunique()==35 and len(o)==3086, (k, len(o))
    o.to_csv(f'{V}/pred_tuned_{k}.csv', index=False)
    lowmu = np.array([fis.partition(np.array([h]), anc[s])['Low'][0] for h, s in zip(o.hf, o.subject)])
    o.assign(stress_score=o.stress_score*lowmu).to_csv(f'{V}/hybrid_tuned_{k}.csv', index=False)
    rows += [summ(o, f'tuned {k}'), summ(o.assign(stress_score=o.stress_score*lowmu), f'tuned {k} x fuzzy still')]
    p = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{V}/tuned_{k}_*_params.csv'))]); print(p.drop(columns='subject').value_counts().head(3))
pd.DataFrame(rows).to_csv(f'{V}/tuned_summary.csv', index=False)
