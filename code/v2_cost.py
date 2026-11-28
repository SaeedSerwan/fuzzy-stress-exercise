import os, time, warnings, numpy as np, pandas as pd, fis
warnings.filterwarnings('ignore')
import experiments as E
from experiments2 import EXTRA
from xgboost import XGBClassifier
from prep2 import feats
from ext_common import vib
w = pd.read_csv('../results/windows2.csv'); F = ['sweat_rel','d_hr','hf']; X3 = w[F]; y = w.label.map({c:i for i,c in enumerate(E.CLASSES)}).values; out = {}
fz = fis.FuzzyStressExercise(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}).fit(w)
t = time.perf_counter(); [fz.predict(w) for _ in range(20)]; out['Fuzzy system'] = dict(us_per_window=1e6*(time.perf_counter()-t)/(20*len(w)), parameters=12)
seg = np.random.default_rng(0).normal(size=(960,3)); t = time.perf_counter(); [vib(seg, 32.0) for _ in range(2000)]; out['Vibration feature'] = dict(us_per_window=1e6*(time.perf_counter()-t)/2000, parameters=0)
models = {'Logistic Regression': E.MODELS['Logistic Regression'](), 'Random Forest': E.MODELS['Random Forest'](),
          'XGBoost': XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0),
          'MLP (32-16)': EXTRA['MLP (32-16)'](), 'SVM (RBF)': EXTRA['SVM (RBF)'](), 'Decision tree (depth 3)': EXTRA['Decision tree (depth 3)']()}
for n, m in models.items():
    m.fit(X3, y); t = time.perf_counter()
    for _ in range(20): m.predict_proba(X3)
    us = 1e6*(time.perf_counter()-t)/(20*len(w))
    if n == 'Random Forest': par = sum(e.tree_.node_count for e in m.estimators_)
    elif n == 'XGBoost': par = sum(len(x.split('\n'))-1 for x in m.get_booster().get_dump())
    elif n == 'Decision tree (depth 3)': par = m.tree_.node_count
    elif n.startswith('MLP'): mm = m[-1]; par = sum(c.size for c in mm.coefs_)+sum(c.size for c in mm.intercepts_)
    elif n.startswith('SVM'): par = int(m[-1].support_vectors_.size + m[-1].dual_coef_.size)
    else: par = int(m[-1].coef_.size + m[-1].intercept_.size)
    out[n] = dict(us_per_window=us, parameters=par)
pd.DataFrame(out).T.to_csv('../results/v2/cost.csv'); print(pd.DataFrame(out).T.round(1))
