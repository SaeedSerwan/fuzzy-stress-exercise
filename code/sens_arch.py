"""Architecture sensitivity analysis (LOSO on the main dataset): each design choice varied one at a time."""
import sys, json, numpy as np, pandas as pd, fis
from experiments import tune_thresholds, fuzzy_classes, metrics
U = fis.U; G = 2*np.sqrt(2*np.log(2))
def gauss_partition(x, p):
    lo, md, hi = p; sl = max(md-lo, 1e-9)/G; sh = max(hi-md, 1e-9)/G
    low = np.where(x <= lo, 1.0, np.exp(-(x-lo)**2/(2*sl**2)))
    med = np.where(x <= md, np.exp(-(x-md)**2/(2*sl**2)), np.exp(-(x-md)**2/(2*sh**2)))
    high = np.where(x >= hi, 1.0, np.exp(-(x-hi)**2/(2*sh**2)))
    return {'Low': low, 'Medium': med, 'High': high}
class Var(fis.FuzzyStressExercise):
    def __init__(self, mf='tri', tnorm='min', agg='max', defuzz='centroid', stat='median', drop=None, **kw):
        rules = [r for i, r in enumerate(fis.RULES) if drop is None or i+1 != drop]
        super().__init__(rules=rules, **kw); self.o = dict(mf=mf, tnorm=tnorm, agg=agg, defuzz=defuzz, stat=stat)
    def fit(self, df):
        if self.o['stat'] == 'median': return super().fit(df)
        f = (lambda s: s.mean()) if self.o['stat']=='mean' else (lambda s: s.quantile(0.5))
        ex = df.label.isin(['aerobic','anaerobic']); self.params = {}
        for v, c in self.cols.items():
            if v == 'motion': p = [f(df.loc[df.label.isin(['rest','stress']), c]), f(df.loc[df.label=='aerobic', c]), f(df.loc[df.label=='anaerobic', c])]
            else: p = [f(df.loc[df.label=='rest', c]), f(df.loc[df.label=='stress', c]), f(df.loc[ex, c])]
            self.params[v] = sorted(p)
        return self
    def fuzzify(self, df):
        part = gauss_partition if self.o['mf']=='gauss' else fis.partition
        return {v: part(df[c].values, self.params[v]) for v, c in self.cols.items()}
    def predict(self, df):
        mu = self.fuzzify(df); n = len(df); agg = {o: np.zeros((n, len(U))) for o in self.out_mf}
        for ante, out, cons in self.rules:
            w = np.ones(n)
            for v, term in ante.items(): w = np.minimum(w, mu[v][term]) if self.o['tnorm']=='min' else w*mu[v][term]
            clip = np.minimum(w[:,None], self.out_mf[out][cons][None,:])
            agg[out] = np.maximum(agg[out], clip) if self.o['agg']=='max' else np.minimum(1.0, agg[out]+clip)
        res = {}
        for o, a in agg.items():
            s = a.sum(1)
            if self.o['defuzz'] == 'centroid': y = (a*U).sum(1)/np.maximum(s, 1e-12)
            elif self.o['defuzz'] == 'bisector':
                c = np.cumsum(a, 1); y = U[np.argmax(c >= c[:, -1:]/2, axis=1)]
            else:
                mx = a.max(1, keepdims=True); m = (a >= mx-1e-9) & (mx > 0); y = (m*U).sum(1)/np.maximum(m.sum(1), 1)
            res[o] = np.where(s > 0, y, 0.0)
        return pd.DataFrame({'stress_level': res['stress'], 'exercise_intensity': res['exercise']}, index=df.index)
w = pd.read_csv('../results/windows2.csv'); S = sorted(w.subject.unique()); HF = {'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}
grid = np.linspace(10, 90, 81)
def evaluate(name, kw, cols=HF, data=w):
    outs = []
    for s in S:
        tr, te = data[data.subject!=s], data[data.subject==s]; m = Var(cols=cols, **kw).fit(tr)
        th = tune_thresholds(m.predict(tr), tr.label.values); p = m.predict(te)
        outs.append(te.join(p).assign(pred=fuzzy_classes(p, *th), stress_score=p.stress_level/100))
    o = pd.concat(outs); r,_ = metrics(o, graded=True)
    st = o.stress_score[o.label=='stress'].values; ex = o.stress_score[o.label.isin(['aerobic','anaerobic'])].values
    area = np.mean([100*(ex>=t).mean() for t in np.quantile(st, 1-grid/100)])
    return dict(variant=name, misfire=r['Exercise misfire (%)'], sens=r['Stress detected (%)'], rest_fa=r['Rest false alarm (%)'], auc=r['AUC stress vs rest'],
                area=area, acc=r['4-class accuracy (%)'], f1=r['4-class macro-F1'], rho=r['Intensity vs cycling cadence rho (median)'], sprint=r['Intensity: sprint > aerobic (%subjects)'])
CONF = {'Proposed (triangular, min, max, centroid, median)': {},
        'Gaussian membership functions': dict(mf='gauss'), 'Product t-norm (AND)': dict(tnorm='prod'),
        'Bounded-sum aggregation': dict(agg='sum'), 'Bisector defuzzification': dict(defuzz='bisector'),
        'Mean-of-maximum defuzzification': dict(defuzz='mom'), 'Mean instead of median anchors': dict(stat='mean')}
CONF.update({f'Without rule R{i}': dict(drop=i) for i in range(1, 16)})
if __name__ == '__main__':
    keys = list(CONF)[int(sys.argv[1]):int(sys.argv[2])]
    res = [evaluate(k, CONF[k]) for k in keys]
    pd.DataFrame(res).to_csv(f'../results/v2/sens_arch_{sys.argv[1]}.csv', index=False); print(pd.DataFrame(res).round(3).to_string(index=False))
