import sys, numpy as np, pandas as pd, fis
from sklearn.metrics import roc_auc_score
from experiments import tune_thresholds, fuzzy_classes, metrics
from v4_rules import RULES_V2, RULES_V2B, RULES_V2C, add_rel_sweat
w = add_rel_sweat(pd.read_csv('../results/windows2.csv')); S = sorted(w.subject.unique())
V = {'v1 (current)': dict(cols={'sweat':'eda_slope','heart':'d_hr','motion':'hf'}, rules=fis.RULES),
     'A: relative sweat': dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}, rules=fis.RULES),
     'B: exercise needs heart': dict(cols={'sweat':'eda_slope','heart':'d_hr','motion':'hf'}, rules=RULES_V2),
     'Bm: exercise needs heart (moderate)': dict(cols={'sweat':'eda_slope','heart':'d_hr','motion':'hf'}, rules=RULES_V2B),
     'A+Bm': dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}, rules=RULES_V2B),
     'A+Bm+C (AND calm)': dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}, rules=RULES_V2C),
     'A+B (v2)': dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}, rules=RULES_V2)}
grid = np.linspace(10, 90, 81)
for k in sys.argv[1:] or V:
    outs = []
    for s in S:
        tr, te = w[w.subject!=s], w[w.subject==s]; m = fis.FuzzyStressExercise(**V[k]).fit(tr)
        th = tune_thresholds(m.predict(tr), tr.label.values); p = m.predict(te)
        outs.append(te.join(p).assign(pred=fuzzy_classes(p, *th), stress_score=p.stress_level/100))
    o = pd.concat(outs); r,_ = metrics(o, graded=True)
    st = o.stress_score[o.label=='stress'].values; ex = o.stress_score[o.label.isin(['aerobic','anaerobic'])].values
    area = np.mean([100*(ex>=t).mean() for t in np.quantile(st, 1-grid/100)])
    o.to_csv("../results/v2/pred_v4_"+k.split(":")[0].replace(" ","").replace("+","_").replace("(","").replace(")","")+".csv", index=False)
    print(f"{k:24s} misfire {r['Exercise misfire (%)']:.1f} sens {r['Stress detected (%)']:.1f} restFA {r['Rest false alarm (%)']:.1f} AUC {r['AUC stress vs rest']:.3f} area {area:.1f} acc {r['4-class accuracy (%)']:.1f} F1 {r['4-class macro-F1']:.3f} rho {r['Intensity vs cycling cadence rho (median)']:.2f} spr {r['Intensity: sprint > aerobic (%subjects)']:.0f}", flush=True)
