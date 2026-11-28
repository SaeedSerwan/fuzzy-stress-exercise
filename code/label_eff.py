"""Label efficiency: exercise data from only k training people (stress-session data from all training people).
Fuzzy anchors vs four-class black boxes on the same data. LOSO, 3 random draws per k."""
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
import fis
w = pd.read_csv('../results/windows2.csv'); S = sorted(w.subject.unique()); F = ['sweat_rel','d_hr','hf']
CL = ['rest','stress','aerobic','anaerobic']; EXP = sorted(w[w.session!='STRESS'].subject.unique())
grid = np.linspace(10, 90, 81)
def mk(name):
    if name=='LR': return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced'))
    if name=='RF': return RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', random_state=0, n_jobs=-1)
    if name=='XGB': return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0, n_jobs=2)
    if name=='MLP': return make_pipeline(StandardScaler(), MLPClassifier((32,16), max_iter=600, early_stopping=True, random_state=0))
def fit4(name, tr):
    y = tr.label.map({c:i for i,c in enumerate(CL)}).values; m = mk(name)
    present = np.unique(y)
    if name=='XGB':
        # remap to contiguous labels
        mp = {c:i for i,c in enumerate(present)}; yy = np.array([mp[v] for v in y]); cw = len(yy)/(len(present)*np.bincount(yy))
        m.fit(tr[F], yy, sample_weight=cw[yy]); return m, list(present)
    m.fit(tr[F], y); return m, list(m.classes_) if not hasattr(m, 'steps') else list(m.steps[-1][1].classes_)
def pstress(m, cls, te):
    pr = m.predict_proba(te[F]); return pr[:, cls.index(1)] if 1 in cls else np.zeros(len(te))
ks = [int(a) for a in sys.argv[1].split(',')]; seeds = [int(a) for a in sys.argv[2].split(',')]; models = sys.argv[3].split(',')
rows = []
for k in ks:
    for seed in seeds:
        rng = np.random.default_rng(seed*100+k); outs = {m: [] for m in ['Fuzzy']+models}
        for s in S:
            pool = [p for p in EXP if p != s]; keep = set(rng.choice(pool, min(k, len(pool)), replace=False))
            tr = w[(w.subject!=s) & ((w.session=='STRESS') | (w.subject.isin(keep)))]; te = w[w.subject==s]
            fz = fis.FuzzyStressExercise(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}).fit(tr)
            outs['Fuzzy'].append(te[['subject','label']].assign(score=fz.predict(te).stress_level.values/100))
            for mname in models:
                m, cls = fit4(mname, tr); outs[mname].append(te[['subject','label']].assign(score=pstress(m, cls, te)))
        for mname, lst in outs.items():
            o = pd.concat(lst); st = o[o.label=='stress'].score.values; ex = np.sort(o[o.label.isin(['aerobic','anaerobic'])].score.values)
            thr = np.quantile(st, 1-grid/100); area = np.mean(100*(len(ex)-np.searchsorted(ex, thr, side='left'))/len(ex))
            q = o[o.label.isin(['rest','stress'])]
            rows.append(dict(k=k, seed=seed, model=mname, area=area, misfire=100*(ex>=0.5).mean(), auc=roc_auc_score(q.label=='stress', q.score)))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f'../results/label_eff_{sys.argv[1].replace(",","-")}_{sys.argv[2].replace(",","-")}_{sys.argv[3].replace(",","-")}.csv', index=False)
