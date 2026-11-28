import sys, numpy as np, pandas as pd, fis
from experiments import tune_thresholds, fuzzy_classes, metrics
w = pd.read_csv('../results/windows2.csv'); w['hr_slope'] = w.hr_slope.fillna(0); w['scr_amp'] = w.scr_amp.fillna(0); S = sorted(w.subject.unique())
V = {'v3b: five-level + trend': dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf','trend':'hr_slope'}, rules=fis.RULES_V6, out_mf=fis.OUT_MF5),
     'v3: five-level output': dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}, rules=fis.RULES_V5, out_mf=fis.OUT_MF5),
     'v2': dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}),
     'v2 + trend rule': dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf','trend':'hr_slope'}, rules=fis.RULES_V3),
     'v2, SCR sweat': dict(cols={'sweat':'scr_amp','heart':'d_hr','motion':'hf'}),
     'v2 + trend, SCR sweat': dict(cols={'sweat':'scr_amp','heart':'d_hr','motion':'hf','trend':'hr_slope'}, rules=fis.RULES_V3)}
grid = np.linspace(10, 90, 81); from sklearn.metrics import confusion_matrix
for k in (sys.argv[1:] or V):
    outs = []
    for s in S:
        tr, te = w[w.subject!=s], w[w.subject==s]; m = fis.FuzzyStressExercise(**V[k]).fit(tr)
        th = tune_thresholds(m.predict(tr), tr.label.values); p = m.predict(te)
        outs.append(te.join(p).assign(pred=fuzzy_classes(p, *th), stress_score=p.stress_level/100))
    o = pd.concat(outs); r,_ = metrics(o, graded=True)
    st = o.stress_score[o.label=='stress'].values; ex = o.stress_score[o.label.isin(['aerobic','anaerobic'])].values
    area = np.mean([100*(ex>=t).mean() for t in np.quantile(st, 1-grid/100)])
    L=['rest','stress','aerobic','anaerobic']; cm = confusion_matrix(o.label, o.pred, labels=L); rec = (100*cm.diagonal()/cm.sum(1)).round(0)
    o.to_csv('../results/v2/pred_v7_'+k.replace(' ','').replace(',','_').replace('+','p')+'.csv', index=False)
    print(f"{k:24s} misfire {r['Exercise misfire (%)']:.1f} sens {r['Stress detected (%)']:.1f} restFA {r['Rest false alarm (%)']:.1f} AUC {r['AUC stress vs rest']:.3f} area {area:.1f} acc {r['4-class accuracy (%)']:.1f} F1 {r['4-class macro-F1']:.3f} rho {r['Intensity vs cycling cadence rho (median)']:.2f} spr {r['Intensity: sprint > aerobic (%subjects)']:.0f} recall(rest,stress,aer,sprint) {rec}", flush=True)
