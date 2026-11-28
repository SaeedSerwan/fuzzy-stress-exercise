"""Variants: seated-coverage anchor for 'still' + weighted suppression rules."""
import sys, numpy as np, pandas as pd, fis
from fuzzy2 import w, run, op
from experiments import metrics
class FIS2(fis.FuzzyStressExercise):
    def __init__(self, low_q=0.5, weights=None, **kw):
        super().__init__(**kw); self.low_q = low_q; self.weights = weights or {}
    def fit(self, df):
        super().fit(df)
        c = self.cols['motion']; seated = df.loc[df.label.isin(['rest','stress']), c]
        p = self.params['motion']; p[0] = seated.quantile(self.low_q); self.params['motion'] = sorted(p)
        return self
    def predict(self, df):
        mu = self.fuzzify(df); n = len(df); U = fis.U
        agg = {o: np.zeros((n, len(U))) for o in fis.OUT_MF}; self.firing_ = []
        for i,(ante, out, cons) in enumerate(self.rules):
            wgt = np.ones(n)
            for v, term in ante.items(): wgt = np.minimum(wgt, mu[v][term])
            wgt = wgt*self.weights.get(i+1, 1.0); self.firing_.append(wgt)
            agg[out] = np.maximum(agg[out], np.minimum(wgt[:,None], fis.OUT_MF[out][cons][None,:]))
        res = {o: np.where(a.sum(1)>0, (a*U).sum(1)/np.maximum(a.sum(1),1e-12), 0.0) for o,a in agg.items()}
        return pd.DataFrame({'stress_level':res['stress'],'exercise_intensity':res['exercise']}, index=df.index)
HF = {'sweat':'eda_slope','heart':'d_hr','motion':'hf'}
V = {}
for q in [0.5, 0.75, 0.9]:
    for c, cols in [('m', None), ('hf', HF)]:
        V[f'{c}_q{q}'] = (lambda q=q, cols=cols: FIS2(low_q=q, cols=cols))
for wt in [0.7, 0.5]:
    V[f'hf_w{wt}'] = (lambda wt=wt: FIS2(cols=HF, weights={7:wt}))
    V[f'hf_q0.75_w{wt}'] = (lambda wt=wt: FIS2(low_q=0.75, cols=HF, weights={7:wt}))
for k in sys.argv[1:]:
    o = run(V[k]); r,_ = metrics(o, graded=True); se, mf = op(o); o.to_csv(f'../results/pred2_{k}.csv', index=False)
    print(f"{k:14s} misfire {r['Exercise misfire (%)']:.1f} sens {r['Stress detected (%)']:.1f} restFA {r['Rest false alarm (%)']:.1f} AUC {r['AUC stress vs rest']:.3f} acc {r['4-class accuracy (%)']:.1f} F1 {r['4-class macro-F1']:.3f} rho {r['Intensity vs cycling cadence rho (median)']:.2f} spr {r['Intensity: sprint > aerobic (%subjects)']:.0f} | @10%FA sens {se:.1f} misfire {mf:.1f}", flush=True)
