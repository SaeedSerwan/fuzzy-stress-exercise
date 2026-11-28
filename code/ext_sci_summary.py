import numpy as np, pandas as pd
w = pd.read_csv('../results/ext/scientisst_windows.csv')
G = {'baseline':'Seated/standing', 'lift':'Arm tasks', 'greetings':'Arm tasks', 'gesticulate':'Arm tasks',
     'walk_before':'Walking', 'stairs (down)':'Walking', 'walk_after':'Walking (after run)', 'run':'Running', 'jumps':'Running'}
w['group'] = w.activity.map(G)
cols = ['Fuzzy (ours)'] + [c[2:] for c in w.columns if c.startswith('p_')]
w['s_Fuzzy (ours)'] = w.stress_level >= 50
for c in cols[1:]: w['s_'+c] = w['p_'+c] >= 0.5
order = ['Seated/standing','Arm tasks','Walking','Walking (after run)','Running']
T = pd.DataFrame({c: [100*w.loc[w.group==g, 's_'+c].mean() for g in order] + [100*w.loc[w.group!='Seated/standing', 's_'+c].mean()] for c in cols}, index=order+['All movement']).T
# subject-balanced overall (each person weighted equally)
T['All movement (per person)'] = [100*w[w.group!='Seated/standing'].groupby('subject')['s_'+c].mean().mean() for c in cols]
T.to_csv('../results/ext/scientisst_false_stress.csv'); print(T.round(1).to_string())
I = w.groupby('group').agg(n=('subject','size'), people=('subject','nunique'), intensity=('exercise_intensity','median'), still=('still', lambda s: 100*(s>=0.5).mean())).loc[order]
I.to_csv('../results/ext/scientisst_intensity.csv'); print(I.round(1))
