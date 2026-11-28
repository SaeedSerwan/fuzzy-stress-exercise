import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R='../results'
w = pd.read_csv(f'{R}/windows.csv', parse_dates=['t'])
x = pd.concat([pd.read_csv(f'{R}/acc_extra_{s}.csv', parse_dates=['t']) for s in ['STRESS','AEROBIC','ANAEROBIC']])
w = w.merge(x, on=['session','folder','t'], how='left')
# recent movement: max motion over the previous 3 windows in same folder/session (time-ordered)
w = w.sort_values(['session','folder','t'])
w['motion_recent'] = w.groupby(['session','folder']).motion.transform(lambda s: s.shift(1).rolling(4, min_periods=1).max()).fillna(w.motion)
w.to_csv(f'{R}/windows2.csv', index=False)
ex = w.label.isin(['aerobic','anaerobic'])
for c in ['motion','m_axes','rhythm','band','hf','motion_recent','d_hr','eda_slope']:
    v = w[c]
    a1 = roc_auc_score((w.label=='stress')[w.label.isin(['rest','stress'])], v[w.label.isin(['rest','stress'])])
    a2 = roc_auc_score(ex[w.label.isin(['stress','aerobic','anaerobic'])], v[w.label.isin(['stress','aerobic','anaerobic'])])
    a3 = roc_auc_score((w.label=='anaerobic')[ex], v[ex])
    print(f'{c:14s} stress>rest {a1:.2f}  exercise>stress {a2:.2f}  sprint>aerobic {a3:.2f}')
print(w.groupby('label')[['motion','m_axes','rhythm','band','hf']].median().round(3))
# low-cadence aerobic vs stress
lo = w[(w.label=='aerobic')&(w.level<=75)]; st = w[w.label=='stress']
for c in ['motion','m_axes','rhythm','band','hf']:
    print('lowcad vs stress', c, round(roc_auc_score([1]*len(lo)+[0]*len(st), pd.concat([lo[c],st[c]])),2))
