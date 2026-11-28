"""LOCKED held-out test (see results/ext/PREREGISTRATION_heldout_test.md). No parameter is changed."""
import glob, os, sys, pickle, numpy as np, pandas as pd, fis
from scipy.signal import resample_poly
from ext_common import vib
FM = pickle.load(open('../results/ext/frozen_models.pkl','rb')); anc = FM['fuzzy'].params['motion']
NAME = {1:'walking', 2:'stairs down', 3:'stairs up', 4:'driving'}; rows = []
files = sorted(glob.glob('../data/ext/walkdrive/raw_accelerometry_data/*.csv'))
a, b = int(sys.argv[1]), int(sys.argv[2])
for f in files[a:b]:
    d = pd.read_csv(f, usecols=['activity','lw_x','lw_y','lw_z'])
    seg = (d.activity != d.activity.shift()).cumsum()
    for _, g in d.groupby(seg):
        act = int(g.activity.iloc[0])
        if act not in NAME: continue
        x = resample_poly(g[['lw_x','lw_y','lw_z']].values, 8, 25, axis=0)      # 100 Hz -> 32 Hz
        n = 30*32
        for k in range(len(x)//n): rows.append(dict(subject=os.path.basename(f)[:-4], activity=NAME[act], hf=vib(x[k*n:(k+1)*n], 32.0)))
pd.DataFrame(rows).to_csv(f'../results/ext/walkdrive_part{a}.csv', index=False); print(a, b, len(rows))
