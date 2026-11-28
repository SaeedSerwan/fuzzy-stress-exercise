"""Post hoc, corrected: the vibration input is band energy over the window, so 10-s values are shifted by log10(3) to the 30-s scale."""
import pickle, numpy as np, pandas as pd, fis
from sklearn.metrics import roc_auc_score
M = pickle.load(open('../results/ext/frozen_models.pkl','rb')); p = M['fuzzy'].params['motion']
d = pd.read_csv('../results/ext/walkdrive10_windows.csv'); d['hf30'] = d.hf + np.log10(3)
d['still'] = fis.partition(d.hf30.values, p)['Low']; d['moving'] = d.still < 0.5
pp = d.groupby(['activity','subject']).moving.mean().groupby('activity').mean()*100
S = d.groupby('activity').agg(windows=('subject','size'), people=('subject','nunique'), vib30=('hf30','median'), moving=('moving','mean'), rhythm=('rhythm','median'))
S['moving'] *= 100; S['per_person_moving'] = pp; print(S.round(2))
wd = d[d.activity.isin(['walking','driving'])]; y = (wd.activity=='walking').astype(int)
print('AUC walking>driving  rhythm %.3f  vibration %.3f' % (roc_auc_score(y, wd.rhythm.fillna(0)), roc_auc_score(y, wd.hf30)))
S.to_csv('../results/ext/walkdrive10_summary_corrected.csv')
# 30-s check: driving windows by vibration term
w = pd.read_csv('../results/ext/walkdrive_windows.csv'); mu = fis.partition(w.hf.values, p)
for t in mu: w[t] = mu[t]
print(w.groupby('activity')[['Low','Medium','High']].mean().round(2))
print('driving share with vibration High > 0.5: %.1f%%' % (100*(w[w.activity=='driving'].High>0.5).mean()))
