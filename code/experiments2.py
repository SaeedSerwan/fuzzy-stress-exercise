"""Revision experiments: extended baselines, bootstrap CIs, operating curves,
random-split reproduction, window-length sensitivity, runtime/complexity."""
import os, sys, json, time, warnings, numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
warnings.filterwarnings('ignore')
import experiments as E, fis, prep
R = E.R
part = sys.argv[1]

EXTRA = {
 'SVM (RBF)': lambda: make_pipeline(StandardScaler(), SVC(C=1.0, gamma='scale', probability=True, class_weight='balanced', random_state=0)),
 'k-NN (k=15)': lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
 'Gaussian NB': lambda: GaussianNB(),
 'MLP (32-16)': lambda: make_pipeline(StandardScaler(), MLPClassifier((32,16), max_iter=600, early_stopping=True, random_state=0)),
 'Decision tree (depth 3)': lambda: DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=0),
}
def fname(k): return 'pred_'+k.replace(' ','_').replace('(','').replace(')','').replace(',','').replace('=','')+'.csv'

if part == 'baselines':
    tab = {}
    sel = [sys.argv[2]] if len(sys.argv) > 2 else list(EXTRA)
    for n in sel:
        mk = EXTRA[n]
        o = E.run_ml(n, mk, E.F3); o.to_csv(os.path.join(R, fname(n+' (3 features)')), index=False)
        tab[n+' (3 features)'], _ = E.metrics(o); print('done', n, flush=True)
    print(pd.DataFrame(tab).T.round(3))

if part == 'ci':
    import glob
    rng = np.random.default_rng(0); out = {}
    for f in sorted(glob.glob(os.path.join(R,'pred_*.csv'))):
        o = pd.read_csv(f); subs = o.subject.unique(); g = {s: d for s, d in o.groupby('subject')}
        def stat(d):
            ex = d.label.isin(['aerobic','anaerobic']); q = d[d.label.isin(['rest','stress'])]
            mis = 100*(d.loc[ex,'stress_score']>=0.5).mean()
            auc = roc_auc_score(q.label=='stress', q.stress_score) if q.label.nunique()==2 else np.nan
            acc = 100*accuracy_score(d.label, d.pred)
            return mis, auc, acc
        pt = stat(o); boots = []
        for _ in range(500):
            d = pd.concat([g[s] for s in rng.choice(subs, len(subs))]); boots.append(stat(d))
        b = np.array(boots); lo, hi = np.nanpercentile(b, 2.5, 0), np.nanpercentile(b, 97.5, 0)
        out[os.path.basename(f)[5:-4]] = dict(misfire=pt[0], misfire_lo=lo[0], misfire_hi=hi[0], auc=pt[1], auc_lo=lo[1], auc_hi=hi[1], acc=pt[2], acc_lo=lo[2], acc_hi=hi[2])
        print(os.path.basename(f), [round(x,3) for x in pt], flush=True)
    pd.DataFrame(out).T.to_csv(os.path.join(R,'bootstrap_ci.csv')); print(pd.DataFrame(out).T.round(2))
    # operating curves
    rows = []
    for f in sorted(glob.glob(os.path.join(R,'pred_*.csv'))):
        o = pd.read_csv(f); ex = o.label.isin(['aerobic','anaerobic'])
        for t in np.linspace(0, 1, 101):
            rows.append(dict(model=os.path.basename(f)[5:-4], thr=t, sens=100*(o.loc[o.label=='stress','stress_score']>=t).mean(),
                             misfire=100*(o.loc[ex,'stress_score']>=t).mean(), rest_fa=100*(o.loc[o.label=='rest','stress_score']>=t).mean()))
    pd.DataFrame(rows).to_csv(os.path.join(R,'operating_curves.csv'), index=False)

if part == 'randomsplit':
    w = E.w; res = []
    from xgboost import XGBClassifier
    sss = StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=0)
    y = w.label.map({c:i for i,c in enumerate(E.CLASSES)}).values
    for k,(tr,te) in enumerate(sss.split(w, y)):
        a, b = w.iloc[tr], w.iloc[te]
        m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0)
        cw = len(tr)/(4*np.bincount(y[tr], minlength=4)); m.fit(a[E.FALL], y[tr], sample_weight=cw[y[tr]])
        acc_x = accuracy_score(y[te], m.predict(b[E.FALL]))
        fz = fis.FuzzyStressExercise().fit(a); th = E.tune_thresholds(fz.predict(a), a.label.values)
        p = fz.predict(b); acc_f = accuracy_score(b.label, E.fuzzy_classes(p, *th))
        # stress vs rest detector, as in the dataset paper
        sa, sb = a[a.session=='STRESS'], b[b.session=='STRESS']; ys = (sa.label=='stress').astype(int)
        d = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0)
        cws = len(ys)/(2*np.bincount(ys)); d.fit(sa[E.FALL], ys, sample_weight=cws[ys])
        acc_sr = accuracy_score(sb.label=='stress', d.predict(sb[E.FALL]))
        res.append(dict(split=k, xgb8_4class=acc_x, fuzzy_4class=acc_f, xgb8_stress_rest=acc_sr)); print(res[-1], flush=True)
    r = pd.DataFrame(res); r.to_csv(os.path.join(R,'random_split.csv'), index=False); print(r.mean().round(3), r.std().round(3))

if part == 'window':
    out = []
    from xgboost import XGBClassifier
    for win in [int(sys.argv[2])]:
        prep.WIN = win
        seg = prep.stage_table()
        w = prep.personalise(prep.window_features(seg)).dropna(subset=['eda','hr','temp','motion','eda_b'])
        E.w = w; E.SUBJ = sorted(w.subject.unique())
        of = E.run_fuzzy('fz', E.VARIANTS['Fuzzy (personalised)']); mf, _ = E.metrics(of, graded=True)
        ox = E.run_ml('XGBoost', E.MODELS['XGBoost'], E.FALL); mx, _ = E.metrics(ox)
        out.append(dict(window=win, n=len(w), fz_misfire=mf['Exercise misfire (%)'], fz_auc=mf['AUC stress vs rest'], fz_acc=mf['4-class accuracy (%)'],
                        fz_rho_cad=mf['Intensity vs cycling cadence rho (median)'], xgb_misfire=mx['Exercise misfire (%)'], xgb_auc=mx['AUC stress vs rest'], xgb_acc=mx['4-class accuracy (%)']))
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(os.path.join(R,'window_%s.csv'%sys.argv[2]), index=False)

if part == 'cost':
    from xgboost import XGBClassifier
    from sklearn.ensemble import RandomForestClassifier
    w = E.w; X3 = w[E.F3]; y = w.label.map({c:i for i,c in enumerate(E.CLASSES)}).values; out = {}
    fz = fis.FuzzyStressExercise().fit(w)
    t = time.perf_counter(); [fz.predict(w) for _ in range(20)]; out['Fuzzy system'] = dict(us_per_window=1e6*(time.perf_counter()-t)/(20*len(w)), parameters=9+3, rules=13)
    models = {'Logistic Regression': E.MODELS['Logistic Regression'](), 'Random Forest': E.MODELS['Random Forest'](),
              'XGBoost': XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0),
              'MLP (32-16)': EXTRA['MLP (32-16)'](), 'SVM (RBF)': EXTRA['SVM (RBF)'](), 'Decision tree (depth 3)': EXTRA['Decision tree (depth 3)']()}
    for n, m in models.items():
        m.fit(X3, y); t = time.perf_counter()
        for _ in range(20): m.predict_proba(X3)
        us = 1e6*(time.perf_counter()-t)/(20*len(w))
        if n == 'Random Forest': par = sum(e.tree_.node_count for e in m.estimators_)
        elif n == 'XGBoost': par = sum(len(x.split('\n'))-1 for x in m.get_booster().get_dump())
        elif n == 'Decision tree (depth 3)': par = m.tree_.node_count
        elif n.startswith('MLP'): mm = m[-1]; par = sum(c.size for c in mm.coefs_)+sum(c.size for c in mm.intercepts_)
        elif n.startswith('SVM'): par = int(m[-1].support_vectors_.size + m[-1].dual_coef_.size)
        else: par = int(m[-1].coef_.size + m[-1].intercept_.size)
        out[n] = dict(us_per_window=us, parameters=par)
    pd.DataFrame(out).T.to_csv(os.path.join(R,'cost.csv')); print(pd.DataFrame(out).T)
