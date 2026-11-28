"""External test 2: Wrist PPG During Exercise (Shimmer, 256 Hz). Is treadmill walking/running read as movement as reliably as cycling?"""
import glob, os, pickle, numpy as np, pandas as pd, wfdb, fis
from scipy.signal import decimate
from ext_common import vib
D = glob.glob('../data/ext/wrist*')[0]; FM = pickle.load(open('../results/ext/frozen_models.pkl','rb')); anc = FM['fuzzy'].params['motion']
rows = []
for h in sorted(glob.glob(f'{D}/*.hea')):
    rec = h[:-4]; name = os.path.basename(rec); r = wfdb.rdrecord(rec); s = r.sig_name
    acc = np.column_stack([r.p_signal[:, s.index(f'wrist_wide_range_accelerometer_{a}')] for a in 'xyz'])/9.80665   # m/s^2 -> g
    acc = np.column_stack([decimate(acc[:,i], 8, ftype='fir', zero_phase=True) for i in range(3)]); fs = r.fs/8   # 256 -> 32 Hz
    act = name.split('_',1)[1].replace('_',' ')
    n = int(30*fs)
    for k in range(len(acc)//n):
        seg = acc[k*n:(k+1)*n]
        if np.isnan(seg).any(): continue
        rows.append(dict(subject=name.split('_')[0], activity=act, hf=vib(seg, fs)))
w = pd.DataFrame(rows); w['still'] = fis.partition(w.hf.values, anc)['Low']; w['high'] = fis.partition(w.hf.values, anc)['High']
w.to_csv('../results/ext/wrist_windows.csv', index=False)
S = w.groupby('activity').agg(windows=('hf','size'), people=('subject','nunique'), vibration=('hf','median'),
      read_as_moving=('still', lambda x: 100*(x<0.5).mean()), stress_blocked_fully=('still', lambda x: 100*(x==0).mean()))
S.to_csv('../results/ext/wrist_summary.csv'); print(S.round(2)); print('main-study anchors (still/aerobic/sprint):', [round(a,2) for a in anc])
