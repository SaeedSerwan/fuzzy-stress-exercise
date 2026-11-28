"""POST-HOC (not pre-registered): stairs in 10-s windows; acceleration rhythm in walking vs driving."""
import glob, os, sys, pickle, numpy as np, pandas as pd, fis
from scipy.signal import resample_poly
from ext_common import vib
from prep2 import feats
NAME = {1:'walking', 2:'stairs down', 3:'stairs up', 4:'driving'}; rows = []
files = sorted(glob.glob('../data/ext/walkdrive/raw_accelerometry_data/*.csv')); a, b = int(sys.argv[1]), int(sys.argv[2])
for f in files[a:b]:
    d = pd.read_csv(f, usecols=['activity','lw_x','lw_y','lw_z']); seg = (d.activity != d.activity.shift()).cumsum()
    for _, g in d.groupby(seg):
        act = int(g.activity.iloc[0])
        if act not in NAME: continue
        x = resample_poly(g[['lw_x','lw_y','lw_z']].values, 8, 25, axis=0); n = 10*32
        for k in range(len(x)//n):
            s = x[k*n:(k+1)*n]; ft = feats(s, 32.0)
            rows.append(dict(subject=os.path.basename(f)[:-4], activity=NAME[act], hf=vib(s, 32.0), rhythm=ft['rhythm']))
pd.DataFrame(rows).to_csv(f'../results/ext/walkdrive10_part{a}.csv', index=False); print(a, b, len(rows))
