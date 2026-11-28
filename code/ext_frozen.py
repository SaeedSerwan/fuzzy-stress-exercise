"""Fit every model once on all 35 main-study participants and save them (no use of external data)."""
import pickle, warnings, numpy as np, pandas as pd, fis
warnings.filterwarnings('ignore')
import experiments as E
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
w = pd.read_csv('../results/windows2.csv'); F = ['sweat_rel','d_hr','hf']
fz = fis.FuzzyStressExercise(cols={'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}).fit(w)
th = E.tune_thresholds(fz.predict(w), w.label.values)
st = w[w.session=='STRESS']; y = (st.label=='stress').astype(int).values; cw = len(y)/(2*np.bincount(y))
M = {'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
     'Gaussian NB': GaussianNB(), 'Decision tree (depth 3)': DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=0),
     'k-NN (k = 15)': make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
     'SVM (RBF)': make_pipeline(StandardScaler(), SVC(probability=True, class_weight='balanced', random_state=0)),
     'MLP (32-16)': make_pipeline(StandardScaler(), MLPClassifier((32,16), max_iter=600, early_stopping=True, random_state=0)),
     'Random forest': RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', random_state=0, n_jobs=-1),
     'XGBoost': XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=0, verbosity=0),
     'XGBoost (tuned)': XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=0, verbosity=0)}
for k, m in M.items():
    if k.startswith('XGBoost'): m.fit(st[F], y, sample_weight=cw[y])
    else: m.fit(st[F], y)
pickle.dump(dict(fuzzy=fz, thresholds=th, detectors=M, features=F), open('../results/ext/frozen_models.pkl','wb'))
print('anchors', {k:[round(v,3) for v in p] for k,p in fz.params.items()}, 'thresholds', [round(t,1) for t in th])
