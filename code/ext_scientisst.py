"""External test 1: ScientISST MOVE (Empatica E4, everyday activities, no stress tasks). Frozen models, no retraining."""
import os, glob, pickle, numpy as np, pandas as pd, pyedflib, fis
from ext_common import ecg_hr, hr_window, vib, slope
from feat_phys import scr_features, hr_trend
D = '../data/ext/scientisst'; WIN = 30
FM = pickle.load(open('../results/ext/frozen_models.pkl','rb'))
rows = []
for sub in sorted(os.listdir(D)):
    pe, pc = f'{D}/{sub}/empatica.edf', f'{D}/{sub}/scientisst_chest.edf'
    if not (os.path.exists(pe) and os.path.exists(pc)): continue
    e = pyedflib.EdfReader(pe); c = pyedflib.EdfReader(pc)
    ann = [(float(t), float(d), str(l)) for t, d, l in zip(*e.readAnnotations())]
    if not ann: continue
    lab = {e.getSignalLabels()[i]: i for i in range(e.signals_in_file)}
    eda, fe = e.readSignal(lab['eda:dry']), e.getSampleFrequency(lab['eda:dry'])
    acc = np.column_stack([e.readSignal(lab[k]) for k in ['acc_e4:x','acc_e4:y','acc_e4:z']]); fa = e.getSampleFrequency(lab['acc_e4:x'])
    off = (c.getStartdatetime() - e.getStartdatetime()).total_seconds()          # chest time = E4 time - off
    beats = ecg_hr(c.readSignal(c.getSignalLabels().index('ecg:gel')), c.getSampleFrequency(1)) + off   # beat times on E4 clock
    for t, d, l in ann:
        a = t
        while a + WIN <= t + d:
            i0, i1 = int(a*fe), int((a+WIN)*fe); j0, j1 = int(a*fa), int((a+WIN)*fa)
            if i1 <= len(eda) and j1 <= len(acc):
                bt = beats[(beats>=a)&(beats<a+WIN)]; ihr = 60/np.diff(bt) if len(bt)>2 else np.array([]); ok = (ihr>35)&(ihr<220)
                rows.append(dict(subject=sub, activity=l, t=a, eda=np.mean(eda[i0:i1]), eda_raw=eda[i0:i1].tolist(), eda_slope=slope(eda[i0:i1], fe), hf=vib(acc[j0:j1], fa), hr=hr_window(beats, a, a+WIN), hr_slope=hr_trend(bt[1:][ok]-a, ihr[ok]) if ok.sum()>4 else np.nan))
            a += WIN
    e.close(); c.close()
w = pd.DataFrame(rows)
w['activity'] = w.activity.str.replace(r'-\d$', '', regex=True).replace({'walk_before_downstairs':'stairs (down)', 'walk_before_elevatorup':'walk_before', 'walk_before_elevatordown':'walk_before'})
low = w[w.activity.isin(['baseline'])].groupby('subject').hr.median()
alt = w[w.activity.isin(['lift','greetings','gesticulate'])].groupby('subject').hr.median()
w['hr_b'] = w.subject.map(low).fillna(w.subject.map(alt)); w['d_hr'] = w.hr - w.hr_b
elow = w[w.activity.isin(['baseline'])].groupby('subject').eda.median(); ealt = w[w.activity.isin(['lift','greetings','gesticulate'])].groupby('subject').eda.median()
w['eda_b'] = w.subject.map(elow).fillna(w.subject.map(ealt)); w['sweat_rel'] = 100*60*w['eda_slope']/w['eda_b'].clip(lower=0.05)
sc = [scr_features(np.array(x), 4.0, b) for x, b in zip(w.eda_raw, w.eda_b)]; w['scr_n'] = [c[0] for c in sc]; w['scr_amp'] = [c[1] for c in sc]; w = w.drop(columns=['eda_raw'])
w = w.dropna(subset=['sweat_rel','hf','d_hr']).reset_index(drop=True)
# frozen fuzzy system
p = FM['fuzzy'].predict(w); w['stress_level'] = p.stress_level.values; w['exercise_intensity'] = p.exercise_intensity.values
w['still'] = fis.partition(w.hf.values, FM['fuzzy'].params['motion'])['Low']
for k, m in FM['detectors'].items(): w[f'p_{k}'] = m.predict_proba(w[FM['features']])[:,1]
w['p_XGBoost (tuned) + fuzzy gate'] = w['p_XGBoost (tuned)'] * w.still
w.to_csv('../results/ext/scientisst_windows.csv', index=False)
print(len(w), 'windows from', w.subject.nunique(), 'people'); print(w.groupby('activity').agg(n=('hr','size'), hr=('hr','median'), d_hr=('d_hr','median'), hf=('hf','median')).round(2))
