import sys, numpy as np, pandas as pd
import sens_arch as sa
w = pd.read_csv('../results/windows2.csv', parse_dates=['t'])
h = pd.concat([pd.read_csv(f'../results/hfcut_{s}.csv', parse_dates=['t']) for s in ['STRESS','AEROBIC','ANAEROBIC']])
m = w.merge(h, on=['session','folder','t'], how='left'); assert len(m)==len(w)
print('check 3.5 vs hf max abs diff', np.nanmax(np.abs(m['hf_3.5']-m.hf)))
cuts = sys.argv[1:]; res = []
for c in cuts:
    r = sa.evaluate(f'Vibration cut-off {c} Hz', {}, cols={'sweat':'sweat_rel','heart':'d_hr','motion':f'hf_{c}'}, data=m); res.append(r)
d = pd.DataFrame(res); d.to_csv(f'../results/v2/sens_cut_{"_".join(cuts)}.csv', index=False); print(d.round(3).to_string(index=False))
