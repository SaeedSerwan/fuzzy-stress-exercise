"""Nested LOSO: the movement measure is chosen inside each outer fold by inner LOSO on the training people only."""
import numpy as np, pandas as pd, fis
from fuzzy2 import Combo, w
from collections import Counter
C = {'swing': lambda: fis.FuzzyStressExercise(), 'swing3': lambda: fis.FuzzyStressExercise(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'m_axes'}),
     'vibration': lambda: fis.FuzzyStressExercise(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}), 'swing+vib': lambda: Combo(['motion','hf'])}
grid = np.linspace(10, 90, 81)
def area(lab, sc):
    st = sc[lab=='stress']; ex = sc[np.isin(lab, ['aerobic','anaerobic'])]
    return np.mean([100*(ex>=t).mean() for t in np.quantile(st, 1-grid/100)])
S = sorted(w.subject.unique()); pick = {}; outs = []
for s in S:
    tr = w[w.subject!=s]; inner = sorted(tr.subject.unique()); score = {}
    for k, mk in C.items():
        sc = np.empty(len(tr)); lab = tr.label.values
        for u in inner:
            m = mk().fit(tr[tr.subject!=u]); idx = (tr.subject==u).values; sc[idx] = m.predict(tr[idx]).stress_level.values
        score[k] = area(lab, sc)
    best = min(score, key=score.get); pick[s] = best
    te = w[w.subject==s]; p = C[best]().fit(tr).predict(te); outs.append(te[['subject','label']].assign(stress_score=p.stress_level.values/100))
o = pd.concat(outs); print(Counter(pick.values()))
ex = o.label.isin(['aerobic','anaerobic']); print('nested misfire', round(100*(o.stress_score[ex]>=.5).mean(),1), 'sens', round(100*(o.stress_score[o.label=='stress']>=.5).mean(),1), 'area', round(area(o.label.values, o.stress_score.values),1))
