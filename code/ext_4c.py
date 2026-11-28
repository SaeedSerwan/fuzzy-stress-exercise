"""Frozen FOUR-CLASS models (trained on all four classes of the 35 main-study participants) applied to ScientISST MOVE."""
import pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
FM = pickle.load(open('../results/ext/frozen_models.pkl','rb')); F = FM['features']
w = pd.read_csv('../results/windows2.csv'); CL = ['rest','stress','aerobic','anaerobic']; y = w.label.map({c:i for i,c in enumerate(CL)}).values
cw = len(y)/(4*np.bincount(y)); M4 = {}
for k, m in FM['detectors'].items():
    m4 = clone(m)
    if k.startswith('XGBoost'): m4.fit(w[F], y, sample_weight=cw[y])
    else: m4.fit(w[F], y)
    M4[k] = m4
pickle.dump(M4, open('../results/ext/frozen_models_4class.pkl','wb'))
s = pd.read_csv('../results/ext/scientisst_windows.csv')
G = {'baseline':'Seated/standing', 'lift':'Arm tasks', 'greetings':'Arm tasks', 'gesticulate':'Arm tasks',
     'walk_before':'Walking', 'stairs (down)':'Walking', 'walk_after':'Walking (after run)', 'run':'Running', 'jumps':'Running'}
s['group'] = s.activity.map(G); mv = s.group!='Seated/standing'; rows = []
for k, m in M4.items():
    p = m.predict_proba(s[F])[:,1]; s['q_'+k] = p
    rows.append(dict(model=k+' [4-class]', movement_per_person=100*(pd.Series(p[mv.values]>=0.5, index=s.index[mv]).groupby(s.subject[mv]).mean().mean()),
                     seated=100*(p[~mv.values]>=0.5).mean(), seated_n=(~mv).sum()))
rows.append(dict(model='Fuzzy (ours)', movement_per_person=100*(s[mv].stress_level>=50).groupby(s.subject[mv]).mean().mean(), seated=100*(s[~mv].stress_level>=50).mean(), seated_n=(~mv).sum()))
R = pd.DataFrame(rows); R.to_csv('../results/ext/scientisst_4class.csv', index=False); print(R.round(1).to_string(index=False))
