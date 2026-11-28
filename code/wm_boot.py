import numpy as np, pandas as pd, sens_arch as sa, wang_mendel as wm
grid = np.linspace(10, 90, 81)
def preds(data):
    outs = []
    for s in sa.S:
        tr, te = sa.w[sa.w.subject!=s], sa.w[sa.w.subject==s]; wm.WM.data = data; m = wm.WM(cols=sa.HF).fit(tr)
        outs.append(te[['subject','label']].assign(score=m.predict(te).stress_level.values/100))
    return pd.concat(outs)
P = {'stress': preds('stress'), 'all': preds('all')}
P['proposed'] = pd.read_csv('../results/v2/pred_Fuzzy_vibration.csv')[['subject','label','stress_score']].rename(columns={'stress_score':'score'})
G = {k: {s: (g[g.label=='stress'].score.values, g[g.label.isin(['aerobic','anaerobic'])].score.values) for s, g in o.groupby('subject')} for k, o in P.items()}
def area(d, subs):
    st = np.concatenate([d[s][0] for s in subs]); ex = np.sort(np.concatenate([d[s][1] for s in subs]))
    return np.mean(100*(len(ex)-np.searchsorted(ex, np.quantile(st, 1-grid/100), side='left'))/len(ex))
subs = sorted(G['proposed']); rng = np.random.default_rng(0); picks = [rng.choice(subs, len(subs)) for _ in range(1000)]
B = {k: np.array([area(d, p) for p in picks]) for k, d in G.items()}
for k in ['stress','all']:
    d = B[k]-B['proposed']; print(k, round(area(G[k], subs),2), 'diff CI', np.percentile(d, [2.5, 97.5]).round(2))
