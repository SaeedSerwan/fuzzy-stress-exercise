import os, warnings, numpy as np, pandas as pd, fis
warnings.filterwarnings('ignore')
import experiments as E
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
w = pd.read_csv('../results/windows2.csv'); FH = E.FALL+['hf']; HF={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}
sss = StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=0); y = w.label.map({c:i for i,c in enumerate(E.CLASSES)}).values; res=[]
for k,(tr,te) in enumerate(sss.split(w,y)):
    a,b = w.iloc[tr], w.iloc[te]
    m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0)
    cw = len(tr)/(4*np.bincount(y[tr], minlength=4)); m.fit(a[FH], y[tr], sample_weight=cw[y[tr]]); ax = accuracy_score(y[te], m.predict(b[FH]))
    fz = fis.FuzzyStressExercise(cols=HF).fit(a); th = E.tune_thresholds(fz.predict(a), a.label.values); af = accuracy_score(b.label, E.fuzzy_classes(fz.predict(b), *th))
    sa, sb = a[a.session=='STRESS'], b[b.session=='STRESS']; ys=(sa.label=='stress').astype(int)
    d = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0); d.fit(sa[FH], ys, sample_weight=(len(ys)/(2*np.bincount(ys)))[ys])
    res.append(dict(xgb9_4class=ax, fuzzy_4class=af, xgb9_stress_rest=accuracy_score(sb.label=='stress', d.predict(sb[FH]))))
r = pd.DataFrame(res); r.to_csv('../results/v2/random_split.csv', index=False); print(r.mean().round(4)); print(r.std().round(4))
