"""Fuzzy variants with richer movement inputs (LOSO)."""
import sys, numpy as np, pandas as pd, fis
from experiments import tune_thresholds, fuzzy_classes, metrics
w = pd.read_csv('../results/windows2.csv', parse_dates=['t']); SUBJ = sorted(w.subject.unique())

class Combo(fis.FuzzyStressExercise):
    """Movement degree = mean of partitions of several movement measures (stays a Ruspini partition)."""
    def __init__(self, move_cols, **kw):
        super().__init__(**kw); self.move_cols = move_cols
    def fit(self, df):
        super().fit(df); self.mparams = {}
        for c in self.move_cols:
            self.mparams[c] = sorted([df.loc[df.label.isin(['rest','stress']), c].median(),
                                      df.loc[df.label=='aerobic', c].median(), df.loc[df.label=='anaerobic', c].median()])
        return self
    def fuzzify(self, df):
        mu = {v: fis.partition(df[c].values, self.params[v]) for v, c in self.cols.items() if v!='motion'}
        parts = [fis.partition(df[c].values, self.mparams[c]) for c in self.move_cols]
        mu['motion'] = {t: np.mean([p[t] for p in parts], axis=0) for t in ['Low','Medium','High']}
        return mu

def run(make):
    outs = []
    for s in SUBJ:
        tr, te = w[w.subject!=s], w[w.subject==s]
        m = make().fit(tr); th = tune_thresholds(m.predict(tr), tr.label.values); p = m.predict(te)
        outs.append(te.join(p).assign(pred=fuzzy_classes(p, *th), stress_score=p.stress_level/100))
    return pd.concat(outs)

def op(o):
    thr = np.quantile(o.loc[o.label=='rest','stress_score'], 0.90); st = o.stress_score>=thr
    return 100*st[o.label=='stress'].mean(), 100*st[o.label.isin(['aerobic','anaerobic'])].mean()

V = {
 'base':      lambda: fis.FuzzyStressExercise(),
 'hf':        lambda: fis.FuzzyStressExercise(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}),
 'm_axes':    lambda: fis.FuzzyStressExercise(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'m_axes'}),
 'motion+hf': lambda: Combo(['motion','hf']),
 'motion+hf+axes': lambda: Combo(['motion','hf','m_axes']),
}
if __name__ == '__main__':
  for k in sys.argv[1:]:
    o = run(V[k]); r,_ = metrics(o, graded=True); se, mf = op(o)
    o.to_csv(f'../results/pred2_{k}.csv', index=False)
    print(f"{k:15s} misfire {r['Exercise misfire (%)']:.1f} sens {r['Stress detected (%)']:.1f} restFA {r['Rest false alarm (%)']:.1f} AUC {r['AUC stress vs rest']:.3f} acc {r['4-class accuracy (%)']:.1f} F1 {r['4-class macro-F1']:.3f} rho {r['Intensity vs cycling cadence rho (median)']:.2f} sprint>aer {r['Intensity: sprint > aerobic (%subjects)']:.0f} | @10%FA sens {se:.1f} misfire {mf:.1f}")
