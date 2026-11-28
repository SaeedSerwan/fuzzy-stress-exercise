import numpy as np, pandas as pd, fis
from v4_rules import RULES_V2B, add_rel_sweat
m = add_rel_sweat(pd.read_csv('../results/windows2.csv')); w = add_rel_sweat(pd.read_csv('../results/ext/scientisst_windows.csv'))
G = {'baseline':'Seated', 'lift':'Arm tasks', 'greetings':'Arm tasks', 'gesticulate':'Arm tasks', 'walk_before':'Walking', 'stairs (down)':'Walking', 'walk_after':'Walking', 'run':'Running', 'jumps':'Running'}
w['group'] = w.activity.map(G)
V = {'v1': dict(cols={'sweat':'eda_slope','heart':'d_hr','motion':'hf'}, rules=fis.RULES),
     'A (rel. sweat)': dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}, rules=fis.RULES),
     'Bm (heart rule)': dict(cols={'sweat':'eda_slope','heart':'d_hr','motion':'hf'}, rules=RULES_V2B),
     'A+Bm (v2)': dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}, rules=RULES_V2B)}
rows = []
for k, cfg in V.items():
    fz = fis.FuzzyStressExercise(**cfg).fit(m); p = fz.predict(w); st = p.stress_level >= 50
    r = {'variant': k}
    for g in ['Seated','Arm tasks','Walking','Running']:
        sel = w.group==g; r[f'stress% {g}'] = 100*st[sel].mean(); r[f'intensity {g}'] = p.exercise_intensity[sel].median()
    r['stress% movement (per person)'] = 100*st[w.group!='Seated'].groupby(w.subject[w.group!='Seated']).mean().mean()
    rows.append(r)
R = pd.DataFrame(rows).set_index('variant'); print(R.round(1).T.to_string())
