"""Part 3: leave-one-subject-out (LOSO) evaluation of the fuzzy system, ablations and ML baselines."""
import os, json, warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
import fis
warnings.filterwarnings('ignore')
R = os.path.join(os.path.dirname(__file__), '..', 'results')
w = pd.read_csv(os.path.join(R, 'windows.csv'))
SUBJ = sorted(w.subject.unique())
CLASSES = ['rest', 'stress', 'aerobic', 'anaerobic']
F3 = ['eda_slope', 'd_hr', 'motion']
FALL = ['eda', 'eda_slope', 'hr', 'temp', 'motion', 'd_eda', 'd_hr', 'd_temp']

# ---------- fuzzy variants ----------
NO_MOTION_RULES = [
    ({'heart':'Low'},'stress','Low'), ({'sweat':'Low'},'stress','Low'),
    ({'heart':'Medium'},'stress','Medium'), ({'sweat':'Medium'},'stress','Medium'),
    ({'heart':'High'},'stress','High'), ({'sweat':'High'},'stress','High'),
    ({'heart':'Low'},'exercise','None'), ({'heart':'Medium'},'exercise','Moderate'),
    ({'heart':'High'},'exercise','High'),
]
VARIANTS = {
    'Fuzzy (personalised)':        dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'motion'}, rules=fis.RULES),
    'Fuzzy (population, raw HR)':  dict(cols={'sweat':'sweat_rel','heart':'hr','motion':'motion'},   rules=fis.RULES),
    'Fuzzy (no motion input)':     dict(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'motion'}, rules=NO_MOTION_RULES),
}

def fuzzy_classes(p, t_ex, t_an, t_st):
    c = np.where(p.exercise_intensity >= t_ex,
                 np.where(p.exercise_intensity >= t_an, 'anaerobic', 'aerobic'),
                 np.where(p.stress_level >= t_st, 'stress', 'rest'))
    return c

def fast_macro_f1(y, yp):
    f = []
    for c in CLASSES:
        tp = np.sum((y==c)&(yp==c)); fp = np.sum((y!=c)&(yp==c)); fn = np.sum((y==c)&(yp!=c))
        f.append(2*tp/max(2*tp+fp+fn, 1))
    return np.mean(f)

def tune_thresholds(p, y):
    best = (-1, None); y = np.asarray(y)
    for te in range(30, 71, 5):
        for ta in range(te+5, 96, 5):
            for ts in range(30, 71, 5):
                f = fast_macro_f1(y, fuzzy_classes(p, te, ta, ts))
                if f > best[0]: best = (f, (te, ta, ts))
    return best[1]

def run_fuzzy(name, cfg):
    outs = []
    for s in SUBJ:
        tr, te = w[w.subject != s], w[w.subject == s]
        m = fis.FuzzyStressExercise(**cfg).fit(tr)
        th = tune_thresholds(m.predict(tr), tr.label.values)
        p = m.predict(te)
        outs.append(te.join(p).assign(pred=fuzzy_classes(p, *th), stress_score=p.stress_level/100))
    return pd.concat(outs)

# ---------- ML baselines ----------
MODELS = {
    'Logistic Regression': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
    'Random Forest':       lambda: RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', random_state=0, n_jobs=-1),
    'XGBoost':             lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0),
}

def run_ml(name, mk, feats):
    outs = []
    for s in SUBJ:
        tr, te = w[w.subject != s], w[w.subject == s]
        # (a) four-class model
        m = mk(); y = tr.label.map({c:i for i,c in enumerate(CLASSES)})
        if name == 'XGBoost':
            cw = len(y)/(4*np.bincount(y, minlength=4)); m.fit(tr[feats], y, sample_weight=cw[y])
        else: m.fit(tr[feats], y)
        pr = m.predict_proba(te[feats])
        # (b) conventional stress detector trained on the stress session only (rest vs stress)
        trs = tr[tr.session == 'STRESS']; d = mk(); ys = (trs.label == 'stress').astype(int)
        if name == 'XGBoost':
            cw = len(ys)/(2*np.bincount(ys)); d.fit(trs[feats], ys, sample_weight=cw[ys])
        else: d.fit(trs[feats], ys)
        outs.append(te.assign(pred=np.array(CLASSES)[pr.argmax(1)],
                              stress_score=d.predict_proba(te[feats])[:,1],      # detector-only score
                              stress_score_4c=pr[:,1]))
    return pd.concat(outs)

# ---------- metrics ----------
def metrics(o, graded=False):
    ex = o.label.isin(['aerobic','anaerobic'])
    q = o[o.label.isin(['rest','stress'])]
    r = {
        'AUC stress vs rest': roc_auc_score(q.label=='stress', q.stress_score),
        'Exercise misfire (%)': 100*(o.loc[ex,'stress_score'] >= 0.5).mean(),
        'Rest false alarm (%)': 100*(o.loc[o.label=='rest','stress_score'] >= 0.5).mean(),
        'Stress detected (%)': 100*(o.loc[o.label=='stress','stress_score'] >= 0.5).mean(),
        '4-class accuracy (%)': 100*accuracy_score(o.label, o.pred),
        '4-class macro-F1': f1_score(o.label, o.pred, average='macro', labels=CLASSES),
    }
    st = o[o.session=='STRESS'].groupby(['subject','stage']).agg(s=('stress_score','mean'), r=('rating','first')).reset_index()
    rho = [spearmanr(g.s, g.r).correlation for _,g in st.groupby('subject') if g.r.nunique() > 1]
    r['Stress vs self-report rho (median)'] = np.nanmedian(rho)
    if graded:
        a = o[o.session=='AEROBIC'].groupby(['subject','level']).exercise_intensity.mean().reset_index()
        rr = [spearmanr(g.level, g.exercise_intensity).correlation for _,g in a.groupby('subject') if len(g) > 2]
        r['Intensity vs cycling cadence rho (median)'] = np.nanmedian(rr)
        r['Intensity: sprint > aerobic (%subjects)'] = 100*np.mean([
            g[g.label=='anaerobic'].exercise_intensity.mean() > g[g.label=='aerobic'].exercise_intensity.mean()
            for _,g in o[ex].groupby('subject') if g.label.nunique()==2])
    return r, rho

def per_subject_misfire(o):
    ex = o[o.label.isin(['aerobic','anaerobic'])]
    return ex.groupby('subject').apply(lambda g: (g.stress_score>=0.5).mean())

if __name__ == '__main__':
    table, preds, rhos = {}, {}, {}
    for n,cfg in VARIANTS.items():
        o = run_fuzzy(n, cfg); preds[n] = o; table[n], rhos[n] = metrics(o, graded=True); print('done', n)
    for n,mk in MODELS.items():
        o = run_ml(n, mk, F3); preds[n+' (3 features)'] = o; table[n+' (3 features)'], _ = metrics(o); print('done', n)
    o = run_ml('XGBoost', MODELS['XGBoost'], FALL); preds['XGBoost (8 features)'] = o
    table['XGBoost (8 features)'], _ = metrics(o)
    T = pd.DataFrame(table).T
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    print(T.round(3))
    T.to_csv(os.path.join(R, 'main_table.csv'))
    # significance: per-subject exercise misfire, fuzzy vs each detector (paired Wilcoxon)
    base = per_subject_misfire(preds['Fuzzy (personalised)']); sig = {}
    for k in preds:
        if k == 'Fuzzy (personalised)': continue
        other = per_subject_misfire(preds[k]); idx = base.index.intersection(other.index)
        try: sig[k] = wilcoxon(base[idx], other[idx]).pvalue
        except ValueError: sig[k] = 1.0
    print('Wilcoxon p (exercise misfire vs personalised fuzzy):', {k: round(v,4) for k,v in sig.items()})
    json.dump(sig, open(os.path.join(R,'wilcoxon.json'),'w'), indent=1)
    for k,o in preds.items(): o.to_csv(os.path.join(R, 'pred_'+k.replace(' ','_').replace('(','').replace(')','').replace(',','')+'.csv'), index=False)
    cm = confusion_matrix(preds['Fuzzy (personalised)'].label, preds['Fuzzy (personalised)'].pred, labels=CLASSES)
    print(pd.DataFrame(cm, CLASSES, CLASSES))
