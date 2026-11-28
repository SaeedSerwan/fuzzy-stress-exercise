"""Re-run every baseline with the vibration input (same information as the new fuzzy system)."""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import experiments as E
from experiments2 import EXTRA
w = pd.read_csv(os.path.join(E.R,'windows2.csv'), parse_dates=['t']); E.w = w; E.SUBJ = sorted(w.subject.unique())
FH = ['eda_slope','d_hr','hf']; FALLH = E.FALL + ['hf']
ALL = dict(EXTRA); ALL.update({'Logistic Regression': E.MODELS['Logistic Regression'], 'Random Forest': E.MODELS['Random Forest'], 'XGBoost': E.MODELS['XGBoost']})
n = sys.argv[1]; feats = FALLH if len(sys.argv)>2 else FH
tag = n.replace(' ','_').replace('(','').replace(')','').replace('=','') + ('_all' if len(sys.argv)>2 else '_3')
o = E.run_ml(n, ALL[n], feats); o.to_csv(os.path.join(E.R, f'predhf_{tag}.csv'), index=False)
r,_ = E.metrics(o)
thr = np.quantile(o.loc[o.label=='rest','stress_score'], 0.90); st = o.stress_score>=thr
print(f"{tag:28s} misfire {r['Exercise misfire (%)']:.1f} sens {r['Stress detected (%)']:.1f} restFA {r['Rest false alarm (%)']:.1f} AUC {r['AUC stress vs rest']:.3f} acc {r['4-class accuracy (%)']:.1f} F1 {r['4-class macro-F1']:.3f} | @10%FA sens {100*st[o.label=='stress'].mean():.1f} misfire {100*st[o.label.isin(['aerobic','anaerobic'])].mean():.1f}", flush=True)
