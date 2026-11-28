"""Paired subject-bootstrap of curve area: each sensitivity variant minus the proposed design."""
import glob, os, numpy as np, pandas as pd
V='../results/v2'; grid = np.linspace(10, 90, 81)
def area(o):
    st = o[o.label=='stress'].stress_score.values; ex = o[o.label.isin(['aerobic','anaerobic'])].stress_score.values
    return np.mean([100*(ex>=t).mean() for t in np.quantile(st, 1-grid/100)])
P = {'proposed': pd.read_csv(f'{V}/pred_Fuzzy_vibration.csv')[['subject','label','stress_score']]}
for f in sorted(glob.glob(f'{V}/sens_pred/*.csv')): P[os.path.basename(f)[:-4]] = pd.read_csv(f)
G = {k:{s:d for s,d in o.groupby('subject')} for k,o in P.items()}; subs = sorted(G['proposed']); rng = np.random.default_rng(0)
B = {k: [] for k in P}
for b in range(500):
    pick = rng.choice(subs, len(subs))
    for k in P: B[k].append(area(pd.concat([G[k][s] for s in pick])))
rows = []
for k in P:
    d = np.array(B[k])-np.array(B['proposed'])
    rows.append(dict(variant=k, area=area(P[k]), diff=area(P[k])-area(P['proposed']), lo=np.percentile(d,2.5), hi=np.percentile(d,97.5)))
R = pd.DataFrame(rows); R.to_csv(f'{V}/sens_boot.csv', index=False); print(R.round(2).to_string(index=False))
