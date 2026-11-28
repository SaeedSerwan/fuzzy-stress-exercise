"""Extra accelerometer features per 30-s window from raw 32 Hz ACC (axes kept)."""
import os, sys, numpy as np, pandas as pd
from prep import D, OUT, WIN, read_sig
w = pd.read_csv(os.path.join(OUT,'windows.csv'), parse_dates=['t'])
def feats(seg, fs):
    if len(seg) < fs*10: return dict(m_axes=np.nan, rhythm=np.nan, band=np.nan, hf=np.nan)
    m_axes = np.sqrt(np.sum(np.var(seg, axis=0)))
    mag = np.linalg.norm(seg, axis=1); x = mag - mag.mean()
    ac = np.correlate(x, x, 'full')[len(x)-1:]; ac = ac/(ac[0]+1e-12)
    lo, hi = int(fs/3.5), int(fs/0.8)          # 0.8-3.5 Hz periodicity
    rhythm = ac[lo:hi].max()
    F = np.abs(np.fft.rfft(x))**2; f = np.fft.rfftfreq(len(x), 1/fs); tot = F[f>0.3].sum()+1e-12
    band = F[(f>=0.8)&(f<=3.5)].sum()/tot; hf = np.log10(F[(f>3.5)].sum()/len(x)+1e-9)
    return dict(m_axes=m_axes, rhythm=rhythm, band=band, hf=hf)
if __name__ == '__main__':
    part = sys.argv[1]
    rows = []
    for (sess, folder), g in w[w.session==part].groupby(['session','folder'], sort=False):
        t0, fs, x = read_sig(os.path.join(D, sess, folder), 'ACC.csv'); x = x/64.0
        if folder=='S02' and sess=='STRESS': x = x[:49543]
        for r in g.itertuples():
            i0 = int((r.t-t0).total_seconds()*fs); i1 = i0+int(WIN*fs)
            rows.append(dict(session=sess, folder=folder, t=r.t, **feats(x[max(i0,0):max(i1,0)], fs)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'acc_extra_{part}.csv'), index=False); print(part, len(rows))
