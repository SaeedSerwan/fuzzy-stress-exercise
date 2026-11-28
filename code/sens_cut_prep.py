"""Vibration power above several cut-off frequencies, same windows as windows2.csv."""
import os, sys, numpy as np, pandas as pd
from prep import D, OUT, WIN, read_sig
CUTS = [2.0, 2.5, 3.5, 5.0, 8.0]
w = pd.read_csv(os.path.join(OUT,'windows.csv'), parse_dates=['t'])
def hf_at(seg, fs):
    if len(seg) < fs*10: return {f'hf_{c}': np.nan for c in CUTS}
    mag = np.linalg.norm(seg, axis=1); x = mag-mag.mean()
    F = np.abs(np.fft.rfft(x))**2; f = np.fft.rfftfreq(len(x), 1/fs)
    return {f'hf_{c}': np.log10(F[f>c].sum()/len(x)+1e-9) for c in CUTS}
part = sys.argv[1]; rows = []
for (sess, folder), g in w[w.session==part].groupby(['session','folder'], sort=False):
    t0, fs, x = read_sig(os.path.join(D, sess, folder), 'ACC.csv'); x = x/64.0
    if folder=='S02' and sess=='STRESS': x = x[:49543]
    for r in g.itertuples():
        i0 = int((r.t-t0).total_seconds()*fs); i1 = i0+int(WIN*fs)
        rows.append(dict(session=sess, folder=folder, t=r.t, **hf_at(x[max(i0,0):max(i1,0)], fs)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, f'hfcut_{part}.csv'), index=False); print(part, len(rows))
