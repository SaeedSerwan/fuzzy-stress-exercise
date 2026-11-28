import sys, numpy as np, pandas as pd, sens_arch as sa
from experiments import tune_thresholds, fuzzy_classes
w = pd.read_csv('../results/windows2.csv', parse_dates=['t'])
h = pd.concat([pd.read_csv(f'../results/hfcut_{s}.csv', parse_dates=['t']) for s in ['STRESS','AEROBIC','ANAEROBIC']])
m = w.merge(h, on=['session','folder','t'], how='left')
V = {'gauss': dict(mf='gauss'), 'prod': dict(tnorm='prod'), 'sum': dict(agg='sum'), 'bisector': dict(defuzz='bisector'),
     'mom': dict(defuzz='mom'), 'mean': dict(stat='mean'), 'noR7': dict(drop=7), 'noR6': dict(drop=6), 'noR5': dict(drop=5),
     'noR3': dict(drop=3), 'noR4': dict(drop=4), 'noR1': dict(drop=1), 'noR2': dict(drop=2)}
for c in ['2.0','2.5','5.0','8.0']: V[f'cut{c}'] = dict(_col=f'hf_{c}')
for k in sys.argv[1:]:
    kw = dict(V[k]); col = kw.pop('_col', 'hf'); cols = {'sweat':'sweat_rel','heart':'d_hr','motion':col}; outs = []
    for s in sa.S:
        tr, te = m[m.subject!=s], m[m.subject==s]; mod = sa.Var(cols=cols, **kw).fit(tr); p = mod.predict(te)
        outs.append(te[['subject','label']].assign(stress_score=p.stress_level.values/100))
    pd.concat(outs).to_csv(f'../results/v2/sens_pred/{k}.csv', index=False); print(k, flush=True)
