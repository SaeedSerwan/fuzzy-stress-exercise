import os, sys, glob, json, warnings, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, accuracy_score
warnings.filterwarnings('ignore')
from experiments import metrics
V='../results/v2'
P = {os.path.basename(f)[5:-4]: pd.read_csv(f) for f in sorted(glob.glob(f'{V}/pred_*.csv')) if not os.path.basename(f).startswith(('pred_v4_','pred_tuned_'))}
part = sys.argv[1]
def basic(o):
    ex = o.label.isin(['aerobic','anaerobic']); q = o[o.label.isin(['rest','stress'])]
    return dict(misfire=100*(o.loc[ex,'stress_score']>=.5).mean(), sens=100*(o.loc[o.label=='stress','stress_score']>=.5).mean(),
                auc=roc_auc_score(q.label=='stress', q.stress_score), acc=100*accuracy_score(o.label, o.pred))
if part == 'table':
    rows = {}
    for k,o in P.items():
        r,_ = metrics(o, graded=k.startswith('Fuzzy')); rows[k] = r
        thr = np.quantile(o.loc[o.label=='rest','stress_score'], 0.90); st = o.stress_score>=thr
        rows[k]['sens@10'] = 100*st[o.label=='stress'].mean(); rows[k]['misfire@10'] = 100*st[o.label.isin(['aerobic','anaerobic'])].mean()
    T = pd.DataFrame(rows).T; T.to_csv(f'{V}/main_table.csv'); print(T.round(3).to_string())
if part == 'ci':
    rng = np.random.default_rng(0); out = {}
    for k,o in P.items():
        if len(sys.argv)>2 and k not in sys.argv[2:]: continue
        g = {s:d for s,d in o.groupby('subject')}; subs = list(g); B = []
        for _ in range(500):
            d = pd.concat([g[s] for s in rng.choice(subs, len(subs))]); B.append(basic(d))
        B = pd.DataFrame(B); b = basic(o)
        out[k] = {**{m: b[m] for m in b}, **{m+'_lo': B[m].quantile(.025) for m in b}, **{m+'_hi': B[m].quantile(.975) for m in b}}
        print(k, flush=True)
    for k in out: pd.Series(out[k]).to_json(f'{V}/ci_{k}.json')
    print(pd.DataFrame(out).T.round(2).to_string())
if part == 'tests':
    def ps(o): ex = o[o.label.isin(['aerobic','anaerobic'])]; return (ex.stress_score>=.5).groupby(ex.subject).mean()
    f = ps(P['Fuzzy_vibration']); res = {}
    for k,o in P.items():
        if k=='Fuzzy_vibration': continue
        m = ps(o); idx = f.index.intersection(m.index)
        try: res[k] = float(wilcoxon(f[idx], m[idx]).pvalue)
        except ValueError: res[k] = 1.0
    json.dump(res, open(f'{V}/wilcoxon.json','w'), indent=1); print(res)
if part == 'curves':
    rows = []
    for k,o in P.items():
        for t in np.round(np.arange(0,1.0001,0.01),2):
            st = o.stress_score>=t
            rows.append(dict(model=k, thr=t, sens=100*st[o.label=='stress'].mean(), misfire=100*st[o.label.isin(['aerobic','anaerobic'])].mean(), rest_fa=100*st[o.label=='rest'].mean()))
    C = pd.DataFrame(rows); C.to_csv(f'{V}/operating_curves.csv', index=False)
    for s in [40,50]:
        print('misfire at sens>=',s, {k: round(g[g.sens>=s].misfire.min(),1) for k,g in C.groupby('model')})
        print('  restFA there', {k: round(g[g.sens>=s].sort_values('misfire').rest_fa.iloc[0],1) for k,g in C.groupby('model')})
