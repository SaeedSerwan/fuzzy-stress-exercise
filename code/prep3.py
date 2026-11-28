"""Add SCR and heart-rate-trend features to the main-study windows."""
import os, numpy as np, pandas as pd
from prep import D, read_sig, WIN
from feat_phys import scr_features, hr_trend
w = pd.read_csv('../results/windows2.csv', parse_dates=['t']); out = []
for (sess, folder), g in w.groupby(['session','folder'], sort=False):
    t0e, fe, eda = read_sig(os.path.join(D, sess, folder), 'EDA.csv'); eda = eda[:,0]
    t0h, fh, hr = read_sig(os.path.join(D, sess, folder), 'HR.csv'); hr = hr[:,0]
    if folder=='S02' and sess=='STRESS': eda = eda[:6193]
    for r in g.itertuples():
        i0 = int((r.t-t0e).total_seconds()*fe); seg = eda[max(i0,0):max(i0+int(WIN*fe),0)]
        n, amp = scr_features(seg, fe, r.eda_b)
        j0 = int((r.t-t0h).total_seconds()*fh); hs = hr[max(j0,0):max(j0+int(WIN*fh),0)]
        out.append(dict(session=sess, folder=folder, t=r.t, scr_n=n, scr_amp=amp, hr_slope=hr_trend(np.arange(len(hs))/fh, hs)))
x = pd.DataFrame(out); w = w.drop(columns=[c for c in ['scr_n','scr_amp','hr_slope'] if c in w]).merge(x, on=['session','folder','t'], how='left')
w.to_csv('../results/windows2.csv', index=False)
from sklearn.metrics import roc_auc_score
q = w[w.label.isin(['rest','stress'])]; e = w[w.label.isin(['aerobic','anaerobic'])]
for c in ['sweat_rel','scr_n','scr_amp','d_hr','hr_slope']:
    v = q[c].fillna(q[c].median()); print(f"{c:10s} stress>rest AUC {roc_auc_score(q.label=='stress', v):.3f} | sprint>aerobic {roc_auc_score(e.label=='anaerobic', e[c].fillna(e[c].median())):.3f}")
print(w.groupby('label')[['scr_n','scr_amp','hr_slope']].median().round(2))
