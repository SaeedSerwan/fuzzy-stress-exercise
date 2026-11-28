"""Area under the misfire-vs-sensitivity curve (sensitivity 10-90%), subject bootstrap CIs and paired differences."""
import sys, numpy as np, pandas as pd
V='../results/v2'
M = {'Fuzzy (ours)':'pred_Fuzzy_vibration','Fuzzy, swing-based':'pred_Fuzzy_swing','MLP':'pred_MLP','Logistic regression':'pred_LR','k-NN':'pred_kNN',
     'XGBoost-9':'pred_XGB9','Random forest':'pred_RF','SVM':'pred_SVM',
     'XGBoost-9 (tuned)':'pred_tuned_XGB9','Random forest (tuned)':'pred_tuned_RF','SVM (tuned)':'pred_tuned_SVM',
     'XGBoost-9 (tuned) + fuzzy gate':'hybrid_tuned_XGB9','Random forest (tuned) + fuzzy gate':'hybrid_tuned_RF','SVM (tuned) + fuzzy gate':'hybrid_tuned_SVM',
     'XGBoost-9 + fuzzy gate':'gate_soft_XGB9','SVM + fuzzy gate':'gate_soft_SVM','Random forest + fuzzy gate':'gate_soft_RF'}
P = {k: pd.read_csv(f'{V}/{f}.csv')[['subject','label','stress_score']] for k,f in M.items()}
grid = np.linspace(10, 90, 81)
def area(o):
    st = o[o.label=='stress'].stress_score.values; ex = o[o.label.isin(['aerobic','anaerobic'])].stress_score.values
    # misfire at the threshold giving each sensitivity level
    thr = np.quantile(st, 1-grid/100); mis = np.array([100*(ex>=t).mean() for t in thr])
    return mis.mean(), mis
subs = sorted(P['Fuzzy (ours)'].subject.unique()); rng = np.random.default_rng(0)
G = {k:{s:d for s,d in o.groupby('subject')} for k,o in P.items()}
base = {k: area(o)[0] for k,o in P.items()}
B = {k: [] for k in P}
for b in range(200):
    pick = rng.choice(subs, len(subs))
    for k in P: B[k].append(area(pd.concat([G[k][s] for s in pick if s in G[k]]))[0])
rows = []
for k in P:
    d = np.array(B[k]) - np.array(B['Fuzzy (ours)'])
    rows.append(dict(model=k, area=base[k], lo=np.percentile(B[k],2.5), hi=np.percentile(B[k],97.5),
                     diff=base[k]-base['Fuzzy (ours)'], diff_lo=np.percentile(d,2.5), diff_hi=np.percentile(d,97.5)))
R = pd.DataFrame(rows).sort_values('area'); R.to_csv(f'{V}/curve_area.csv', index=False); print(R.round(1).to_string(index=False))
pd.DataFrame({k: area(o)[1] for k,o in P.items()}, index=grid).to_csv(f'{V}/curve_grid.csv')
