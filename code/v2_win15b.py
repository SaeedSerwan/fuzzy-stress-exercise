import os, sys, warnings, numpy as np, pandas as pd, fis
warnings.filterwarnings('ignore')
from prep import D, read_sig
from prep2 import feats
import experiments as E
w = pd.read_csv('../results/v2/windows15.csv', parse_dates=['t']); rows=[]
for (sess, folder), g in w.groupby(['session','folder'], sort=False):
    t0, fs, x = read_sig(os.path.join(D, sess, folder), 'ACC.csv'); x = x/64.0
    if folder=='S02' and sess=='STRESS': x = x[:49543]
    for r in g.itertuples():
        i0 = int((r.t-t0).total_seconds()*fs); rows.append(feats(x[max(i0,0):max(i0+int(15*fs),0)], fs)['hf'])
w['hf'] = rows; w = w.dropna(subset=['hf']); E.w = w; E.SUBJ = sorted(w.subject.unique())
of = E.run_fuzzy('fz', dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}, rules=fis.RULES)); mf,_ = E.metrics(of, graded=True)
ox = E.run_ml('XGBoost', E.MODELS['XGBoost'], E.FALL+['hf']); mx,_ = E.metrics(ox)
r = dict(window=15, n=len(w), fz_misfire=mf['Exercise misfire (%)'], fz_auc=mf['AUC stress vs rest'], fz_acc=mf['4-class accuracy (%)'], fz_rho=mf['Intensity vs cycling cadence rho (median)'],
         xgb_misfire=mx['Exercise misfire (%)'], xgb_auc=mx['AUC stress vs rest'], xgb_acc=mx['4-class accuracy (%)'])
pd.DataFrame([r]).to_csv('../results/v2/window_15.csv', index=False); print(r)
