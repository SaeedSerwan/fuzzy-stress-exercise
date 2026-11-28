import os, numpy as np, pandas as pd, prep
prep.WIN = 15
seg = prep.stage_table(); w = prep.personalise(prep.window_features(seg)).dropna(subset=['eda','hr','temp','motion','eda_b'])
w.to_csv('../results/v2/windows15.csv', index=False); print(len(w))
