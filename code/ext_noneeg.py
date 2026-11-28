"""External test 3: Non-EEG dataset (20 people; relaxation, treadmill walk/jog, cognitive and emotional stress; 8-Hz wristband).
Rule base unchanged; anchors, thresholds and all baselines re-learned by LOSO inside this dataset."""
import glob, warnings, numpy as np, pandas as pd, wfdb, fis
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
from ext_common import swing, slope
from ext_frozen import M as MODELS          # same model definitions (unfitted copies re-created below)
from sklearn.base import clone
D = glob.glob('../data/ext/non-eeg*')[0]; WIN = 30; rows = []
for s in range(1, 21):
    r = wfdb.rdrecord(f'{D}/Subject{s}_AccTempEDA'); a = wfdb.rdann(f'{D}/Subject{s}_AccTempEDA','atr'); fs = r.fs
    h = wfdb.rdrecord(f'{D}/Subject{s}_SpO2HR'); hr = h.p_signal[:, h.sig_name.index('hr')]
    acc = r.p_signal[:, :3]; eda = r.p_signal[:, r.sig_name.index('EDA')]
    bounds = list(a.sample) + [len(eda)]; seen = {}
    for k, lab in enumerate(a.aux_note):
        seen[lab] = seen.get(lab, 0) + 1; t0, t1 = bounds[k]/fs, bounds[k+1]/fs
        if lab == 'EmotionalStress' and (t1-t0) < 120: continue            # 40-s mini segment while instructions are read
        cls = {'Relax':'rest','PhysicalStress':'exercise','CognitiveStress':'stress','EmotionalStress':'stress'}[lab]
        start = t0 + (60 if lab=='PhysicalStress' else 0)                   # skip the 1-min standing part
        x = start
        while x + WIN <= t1:
            i0, i1 = int(x*fs), int((x+WIN)*fs); sub = 'walk' if (lab=='PhysicalStress' and x-t0 < 180) else ('jog' if lab=='PhysicalStress' else '')
            rows.append(dict(subject=s, label=cls, stage=lab, part=sub, first_relax=(lab=='Relax' and seen[lab]==1),
                             eda=np.mean(eda[i0:i1]), eda_slope=slope(eda[i0:i1], fs), motion=swing(acc[i0:i1]), hr=np.nanmean(hr[int(x):int(x+WIN)])))
            x += WIN
w = pd.DataFrame(rows)
w['d_hr'] = w.hr - w.subject.map(w[w.first_relax].groupby('subject').hr.median())
w['eda_b'] = w.subject.map(w[w.first_relax].groupby('subject').eda.median())
from v4_rules import RULES_V2B, RULES_V2C, add_rel_sweat
w = add_rel_sweat(w)
w = w.dropna(subset=['eda_slope','motion','d_hr','sweat_rel']).reset_index(drop=True)
F = ['sweat_rel','d_hr','motion']
class FIS(fis.FuzzyStressExercise):
    def fit(self, df):
        self.params = {}
        for v, c in self.cols.items():
            if v == 'motion':
                p = [df.loc[df.label.isin(['rest','stress']), c].median(), df.loc[df.part=='walk', c].median(), df.loc[df.part=='jog', c].median()]
            else:
                p = [df.loc[df.label=='rest', c].median(), df.loc[df.label=='stress', c].median(), df.loc[df.label=='exercise', c].median()]
            self.params[v] = sorted(p)
        return self
out = {k: np.zeros(len(w)) for k in ['Fuzzy (ours)'] + list(MODELS) + ['XGBoost (tuned) + fuzzy gate', 'XGBoost (tuned), no movement input', 'Random forest, no movement input']}
for s in w.subject.unique():
    tr, te = w[w.subject!=s], w.subject==s
    fz = FIS(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'motion'}).fit(tr)
    out['Fuzzy (ours)'][te] = fz.predict(w[te]).stress_level.values/100
    still = fis.partition(w.loc[te,'motion'].values, fz.params['motion'])['Low']
    trs = tr[tr.label.isin(['rest','stress'])]; y = (trs.label=='stress').astype(int).values; cw = len(y)/(2*np.bincount(y))
    for k, m0 in MODELS.items():
        m = clone(m0)
        if k.startswith('XGBoost'): m.fit(trs[F], y, sample_weight=cw[y])
        else: m.fit(trs[F], y)
        out[k][te] = m.predict_proba(w.loc[te, F])[:,1]
    out['XGBoost (tuned) + fuzzy gate'][te] = out['XGBoost (tuned)'][te]*still
    for kk, base in [('XGBoost (tuned), no movement input','XGBoost (tuned)'), ('Random forest, no movement input','Random forest')]:
        m = clone(MODELS[base]); F2 = ['sweat_rel','d_hr']
        (m.fit(trs[F2], y, sample_weight=cw[y]) if base.startswith('XGB') else m.fit(trs[F2], y)); out[kk][te] = m.predict_proba(w.loc[te, F2])[:,1]
grid = np.linspace(10, 90, 81); res = []
for k, sc in out.items():
    ex, st, re = sc[w.label=='exercise'], sc[w.label=='stress'], sc[w.label=='rest']
    area = np.mean([100*(ex >= t).mean() for t in np.quantile(st, 1-grid/100)])
    q = w.label.isin(['rest','stress'])
    qc = w.stage.isin(['Relax','CognitiveStress']); qe = w.stage.isin(['Relax','EmotionalStress'])
    res.append(dict(model=k, misfire=100*(ex>=.5).mean(), sens=100*(st>=.5).mean(), rest_fa=100*(re>=.5).mean(),
                    auc=roc_auc_score(w.label[q]=='stress', sc[q]), auc_cog=roc_auc_score(w.stage[qc]=='CognitiveStress', sc[qc]), auc_emo=roc_auc_score(w.stage[qe]=='EmotionalStress', sc[qe]), curve_area=area))
R = pd.DataFrame(res).sort_values('curve_area'); R.to_csv('../results/ext/noneeg_results.csv', index=False)
w.assign(**{f'p_{k}': v for k, v in out.items()}).to_csv('../results/ext/noneeg_windows.csv', index=False)
print(len(w), 'windows,', w.subject.nunique(), 'people;', w.label.value_counts().to_dict()); print(R.round(2).to_string(index=False))
