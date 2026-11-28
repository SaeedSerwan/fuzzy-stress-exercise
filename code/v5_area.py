"""Curve summary (mean exercise misfire over 10-90% stress sensitivity) for every detector, incl. four-class models,
with 1000 paired participant resamples. Fast numpy version."""
import sys, numpy as np, pandas as pd
V = '../results/v2'; grid = np.linspace(10, 90, 81)
M = {'Fuzzy (ours)': ('pred_Fuzzy_vibration', 'stress_score')}
for k, f in [('MLP','MLP'),('Logistic regression','LR'),('k-NN','kNN'),('Naive Bayes','NB'),('Decision tree','DT'),('XGBoost-3','XGB3'),('XGBoost-9','XGB9'),('Random forest','RF'),('SVM','SVM')]:
    M[k] = (f'pred_{f}', 'stress_score'); M[k+' [4-class]'] = (f'pred_{f}', 'stress_score_4c')
for k, f in [('XGBoost-9 (tuned)','pred_tuned_XGB9'),('Random forest (tuned)','pred_tuned_RF'),('SVM (tuned)','pred_tuned_SVM'),
             ('XGBoost-9 (tuned) + fuzzy gate','hybrid_tuned_XGB9'),('Random forest (tuned) + fuzzy gate','hybrid_tuned_RF'),('SVM (tuned) + fuzzy gate','hybrid_tuned_SVM'),
             ('XGBoost-9 + fuzzy gate','gate_soft_XGB9'),('SVM + fuzzy gate','gate_soft_SVM'),('Random forest + fuzzy gate','gate_soft_RF')]:
    M[k] = (f, 'stress_score')
def prep(f, c):
    o = pd.read_csv(f'{V}/{f}.csv', usecols=['subject','label',c])
    return {s: (g.loc[g.label=='stress', c].values, g.loc[g.label.isin(['aerobic','anaerobic']), c].values) for s, g in o.groupby('subject')}
P = {k: prep(*v) for k, v in M.items()}
def area(d, subs):
    st = np.concatenate([d[s][0] for s in subs if s in d]); ex = np.sort(np.concatenate([d[s][1] for s in subs if s in d]))
    thr = np.quantile(st, 1-grid/100); mis = 100*(len(ex) - np.searchsorted(ex, thr, side='left'))/len(ex)
    return mis.mean(), mis
subs = sorted(P['Fuzzy (ours)']); rng = np.random.default_rng(0); picks = [rng.choice(subs, len(subs)) for _ in range(1000)]
base = {k: area(d, subs)[0] for k, d in P.items()}
B = {k: np.array([area(d, p)[0] for p in picks]) for k, d in P.items()}
rows = []
for k in P:
    d = B[k]-B['Fuzzy (ours)']
    rows.append(dict(model=k, area=base[k], lo=np.percentile(B[k],2.5), hi=np.percentile(B[k],97.5), diff=base[k]-base['Fuzzy (ours)'], diff_lo=np.percentile(d,2.5), diff_hi=np.percentile(d,97.5)))
R = pd.DataFrame(rows).sort_values('area'); R.to_csv(f'{V}/curve_area.csv', index=False); print(R.round(1).to_string(index=False))
pd.DataFrame({k: area(d, subs)[1] for k, d in P.items()}, index=grid).to_csv(f'{V}/curve_grid.csv')
