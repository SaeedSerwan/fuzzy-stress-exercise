import pyedflib, numpy as np
from ext_common import ecg_hr, hr_window
f = pyedflib.EdfReader('../data/ext/scientisst/JD3K/scientisst_chest.edf'); fs = f.getSampleFrequency(1)
for ch in [0,1]:
    x = f.readSignal(ch); b = ecg_hr(x, fs)
    print(f.getSignalLabels()[ch], 'beats', len(b), 'HR at 0-30s', round(hr_window(b,0,30),1), '| run 1000-1030', round(hr_window(b,1000,1030),1), '| run 2500-2530', round(hr_window(b,2500,2530),1), '| walk_after 2850', round(hr_window(b,2850,2880),1))
