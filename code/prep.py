"""Part 1: segment protocol stages from tags and extract 30-s window features.
Output: results/segments.csv, results/windows.csv
"""
import os, numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), '..', 'data',
    'wearable-device-dataset-from-induced-stress-and-structured-exercise-sessions-1.0.1')
D = os.path.join(ROOT, 'Wearable_Dataset')
OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
WIN = 30  # seconds

# interval index k = time between pts[k] and pts[k+1], pts = [session start] + tags + [session end]
STRESS_V1 = {1:('Baseline','rest'), 3:('Stroop','stress'), 4:('First Rest','rest'),
             5:('TMCT','stress'), 6:('Second Rest','rest'), 7:('Real Opinion','stress'),
             9:('Opposite Opinion','stress'), 11:('Subtract','stress')}
STRESS_V2 = {1:('Baseline','rest'), 2:('TMCT','stress'), 3:('First Rest','rest'),
             4:('Real Opinion','stress'), 6:('Opposite Opinion','stress'),
             7:('Second Rest','rest'), 8:('Subtract','stress')}
AERO_V1_RPM = [60,70,75,80,85,90,95,100,105,110]   # intervals 1..10
AERO_V2 = {2:70, 3:75, 4:80, 5:85, 6:92}            # 6 = 90/95 rpm block

def read_sig(p, name):
    f = os.path.join(p, name)
    hdr = pd.read_csv(f, nrows=2, header=None)
    t0 = pd.to_datetime(str(hdr.iloc[0,0]).split(',')[0]) if not str(hdr.iloc[0,0]).replace('.','').isdigit() \
         else pd.to_datetime(float(hdr.iloc[0,0]), unit='s')
    fs = float(hdr.iloc[1,0])
    x = pd.read_csv(f, skiprows=2, header=None).values
    return t0, fs, x

def points(p):
    t0, fs, eda = read_sig(p, 'EDA.csv')
    end = t0 + pd.Timedelta(seconds=len(eda)/fs)
    try: tags = list(pd.to_datetime(pd.read_csv(os.path.join(p,'tags.csv'), header=None)[0]))
    except Exception: tags = []
    return [t0] + tags + [end]

def stage_table():
    rows = []
    for sess in ['STRESS','AEROBIC','ANAEROBIC']:
        for subj in sorted(os.listdir(os.path.join(D, sess))):
            p = os.path.join(D, sess, subj); pts = points(p); n = len(pts)-1
            sid = subj.split('_')[0]; v2 = sid.startswith('f')
            def add(k, stage, label, level=np.nan):
                if k < n: rows.append(dict(session=sess, folder=subj, subject=sid, stage=stage, label=label,
                                           level=level, start=pts[k], end=pts[k+1]))
            if sess == 'STRESS':
                if subj in ('f07', 'f14_a'): continue           # f07 invalid PPG/TEMP; f14_a has no tags
                for k,(st,lab) in (STRESS_V2 if v2 else STRESS_V1).items(): add(k, st, lab)
            elif sess == 'AEROBIC':
                if subj in ('f05','f06','f07'): continue        # irregular tag sequences
                if v2:
                    for k,r in AERO_V2.items(): add(k, f'{r} rpm', 'aerobic', r)
                elif subj == 'S11_b':
                    add(0, '110 rpm', 'aerobic', 110)
                else:
                    done = {'S03':6, 'S07':7}.get(subj, 10)     # incomplete protocols
                    if subj == 'S11_a': done = 9
                    for i in range(done): add(i+1, f'{AERO_V1_RPM[i]} rpm', 'aerobic', AERO_V1_RPM[i])
            else:
                sprints = [2,4,6,8] if v2 else [1,3,5]
                if subj == 'S16_a': sprints = [1,3]
                if subj == 'S16_b': sprints = [1,3]
                if subj == 'S06': sprints = [1,3]
                for j,k in enumerate(sprints): add(k, f'Sprint {j+1}', 'anaerobic', 1000)
    seg = pd.DataFrame(rows)
    # attach self-reported stress ratings
    sl = pd.concat([pd.read_csv(os.path.join(ROOT,f'Stress_Level_v{v}.csv'), index_col=0) for v in (1,2)])
    seg['rating'] = [sl.loc[r.subject, r.stage] if r.session=='STRESS' and r.subject in sl.index else np.nan
                     for r in seg.itertuples()]
    return seg

def window_features(seg):
    out = []
    for (sess, folder), g in seg.groupby(['session','folder'], sort=False):
        p = os.path.join(D, sess, folder)
        sig = {}
        for name in ['EDA','HR','TEMP','ACC']:
            t0, fs, x = read_sig(p, f'{name}.csv')
            if name == 'ACC': x = np.linalg.norm(x/64.0, axis=1)          # g units
            else: x = x[:,0]
            if folder == 'S02' and sess == 'STRESS': x = x[:{'EDA':6193,'TEMP':6193,'ACC':49543}.get(name, len(x))]  # duplicated data
            sig[name] = (t0, fs, x)
        for r in g.itertuples():
            a = r.start
            while a + pd.Timedelta(seconds=WIN) <= r.end:
                b = a + pd.Timedelta(seconds=WIN); f = {}
                for name,(t0,fs,x) in sig.items():
                    i0 = int((a-t0).total_seconds()*fs); i1 = int((b-t0).total_seconds()*fs)
                    seg_x = x[max(i0,0):max(i1,0)]
                    if name == 'ACC':
                        f['motion'] = np.std(seg_x) if len(seg_x) else np.nan       # dynamic movement (g)
                    elif name == 'EDA':
                        f['eda'] = np.mean(seg_x) if len(seg_x) else np.nan
                        f['eda_slope'] = np.polyfit(np.arange(len(seg_x))/fs, seg_x, 1)[0] if len(seg_x)>4 else np.nan
                    else:
                        f[name.lower()] = np.mean(seg_x) if len(seg_x) else np.nan
                out.append(dict(session=r.session, folder=folder, subject=r.subject, stage=r.stage,
                                label=r.label, level=r.level, rating=r.rating, t=a, **f))
                a = b
    return pd.DataFrame(out)

def personalise(w):
    """Reference = the person's seated Baseline in the stress session (one-off calibration)."""
    base = w[(w.session=='STRESS') & (w.stage=='Baseline')].groupby('subject')[['eda','hr','temp']].median()
    w = w.join(base, on='subject', rsuffix='_b')
    w['d_eda'] = (w.eda - w.eda_b) / w.eda_b.clip(lower=0.05) * 100     # % change
    w['d_hr'] = w.hr - w.hr_b                                              # bpm
    w['d_temp'] = w.temp - w.temp_b                                        # deg C
    return w

if __name__ == '__main__':
    seg = stage_table(); seg.to_csv(os.path.join(OUT,'segments.csv'), index=False)
    w = personalise(window_features(seg)).dropna(subset=['eda','hr','temp','motion','eda_b'])
    w.to_csv(os.path.join(OUT,'windows.csv'), index=False)
    print(seg.groupby(['session','label']).size())
    print('windows:', len(w), 'subjects:', w.subject.nunique())
    print(w.groupby('label')[['d_eda','d_hr','d_temp','motion']].median().round(2))
    print(w.groupby('label').size())
