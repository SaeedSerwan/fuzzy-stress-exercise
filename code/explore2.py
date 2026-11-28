import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R='../results'
def ema(o, a):
    o = o.sort_values(['session','folder','t']).copy()
    o['s'] = o.groupby(['session','folder']).stress_score.transform(lambda s: s.ewm(alpha=a, adjust=False).mean()); return o
def m(o, col='s'):
    rs = o[o.label.isin(['rest','stress'])]; auc = roc_auc_score(rs.label=='stress', rs[col])
    # operating point: max sens with rest FA <=10%
    thr = np.quantile(o.loc[o.label=='rest', col], 0.90)
    st = o[col] >= thr
    return auc, 100*st[o.label=='stress'].mean(), 100*st[o.label.isin(['aerobic','anaerobic'])].mean()
for k in ['Fuzzy_personalised','XGBoost_8_features','Random_Forest_3_features','SVM_RBF_3_features','k-NN_k15_3_features','MLP_32-16_3_features']:
    o = pd.read_csv(f'{R}/pred_{k}.csv', parse_dates=['t'])
    out = []
    for a in [1, 0.5, 0.3, 0.2]:
        auc, se, mf = m(ema(o, a)); out.append(f'a={a}: AUC {auc:.3f} sens@10%FA {se:.1f} misfire {mf:.1f}')
    print(k, ' | '.join(out))
