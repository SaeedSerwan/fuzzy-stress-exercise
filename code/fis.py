"""Part 2: personalised Mamdani fuzzy inference system.
Inputs : sweat (EDA slope, uS/s, rising = sympathetic burst), heart (d_hr, bpm from baseline), motion (ACC std, g)
Outputs: stress level (0-100) and exercise intensity (0-100)
Membership functions form a Ruspini partition whose three anchor points are the medians of the
training subjects' rest / stress / exercise windows (data-driven placement, refit in every LOSO fold).
"""
import numpy as np, pandas as pd

U = np.linspace(0, 100, 201)                     # output universe

def tri(x, a, b, c):
    return np.clip(np.minimum((x-a)/(b-a+1e-12), (c-x)/(c-b+1e-12)), 0, 1)
def left(x, b, c):   # 1 below b, falls to 0 at c
    return np.clip((c-x)/(c-b+1e-12), 0, 1)
def right(x, a, b):  # 0 below a, rises to 1 at b
    return np.clip((x-a)/(b-a+1e-12), 0, 1)

def partition(x, p):
    lo, md, hi = p
    return {'Low': left(x, lo, md), 'Medium': tri(x, lo, md, hi), 'High': right(x, md, hi)}

OUT_MF = {
    'stress':   {'Low': left(U, 0, 50), 'Medium': tri(U, 0, 50, 100), 'High': right(U, 50, 100)},
    'exercise': {'None': left(U, 0, 33), 'Light': tri(U, 0, 33, 67),
                 'Moderate': tri(U, 33, 67, 100), 'High': right(U, 67, 100)},
}

OUT_MF5 = {   # five exercise levels: high aerobic vs maximal (anaerobic) effort
    'stress':   OUT_MF['stress'],
    'exercise': {'None': left(U, 0, 25), 'Light': tri(U, 0, 25, 50), 'Moderate': tri(U, 25, 50, 75),
                 'High': tri(U, 50, 75, 100), 'Maximal': right(U, 75, 100)},
}

# (antecedents, output, consequent) -- AND = min, OR handled by separate rules (max aggregation)
RULES = [
    # --- stress: arousal while still is stress; arousal while moving is explained by exercise
    ({'motion':'Low', 'heart':'Low'},                      'stress', 'Low'),
    ({'motion':'Low', 'sweat':'Low'},                      'stress', 'Low'),
    ({'motion':'Low', 'heart':'Medium'},                   'stress', 'Medium'),
    ({'motion':'Low', 'sweat':'Medium'},                   'stress', 'Medium'),
    ({'motion':'Low', 'heart':'High'},                     'stress', 'High'),
    ({'motion':'Low', 'sweat':'High'},                     'stress', 'High'),
    ({'motion':'Medium'},                                  'stress', 'Low'),
    ({'motion':'High'},                                    'stress', 'Low'),
    # --- exercise intensity: driven by movement, graded by heart rate
    ({'motion':'Low'},                                     'exercise', 'None'),
    ({'motion':'Medium', 'heart':'Low'},                   'exercise', 'Light'),
    ({'motion':'Medium', 'heart':'Medium'},                'exercise', 'Moderate'),
    ({'motion':'Medium', 'heart':'High'},                  'exercise', 'High'),
    ({'motion':'High'},                                    'exercise', 'High'),
]

RULES_V1 = list(RULES)
# v2: exercise intensity requires a cardiac response when the wrist vibrates hard (R13 split into R13-R15)
RULES = RULES_V1[:12] + [
    ({'motion':'High', 'heart':'Low'},    'exercise', 'Moderate'),
    ({'motion':'High', 'heart':'Medium'}, 'exercise', 'High'),
    ({'motion':'High', 'heart':'High'},   'exercise', 'High'),
]
# v3 (candidate): a steeply rising heart rate during hard movement marks the onset of intense exercise
RULES_V3 = RULES + [({'motion':'High', 'trend':'High'}, 'exercise', 'High')]
# v3: five-level exercise output; maximal effort = hard vibration with a high heart rate
RULES_V5 = RULES_V1[:12] + [
    ({'motion':'High', 'heart':'Low'},    'exercise', 'Moderate'),
    ({'motion':'High', 'heart':'Medium'}, 'exercise', 'High'),
    ({'motion':'High', 'heart':'High'},   'exercise', 'Maximal'),
]
RULES_V6 = RULES_V5 + [({'motion':'High', 'trend':'High'}, 'exercise', 'Maximal')]
# FINAL DEFAULT (v3): five-level exercise output, 15 rules
RULES_V2 = RULES
RULES = RULES_V5
OUT_MF = OUT_MF5
COLS = {'sweat':'sweat_rel', 'heart':'d_hr', 'motion':'motion'}

class FuzzyStressExercise:
    def __init__(self, cols=None, rules=None, out_mf=None):
        self.cols = cols or COLS; self.rules = rules if rules is not None else RULES; self.out_mf = out_mf or OUT_MF

    def fit(self, df):
        """Anchor points = medians of rest / stress / exercise training windows."""
        ex = df.label.isin(['aerobic','anaerobic'])
        self.params = {}
        for v, c in self.cols.items():
            if v in ('motion', 'trend'):
                p = [df.loc[df.label.isin(['rest','stress']), c].median(),
                     df.loc[df.label=='aerobic', c].median(),
                     df.loc[df.label=='anaerobic', c].median()]
            else:
                p = [df.loc[df.label=='rest', c].median(),
                     df.loc[df.label=='stress', c].median(),
                     df.loc[ex, c].median()]
            self.params[v] = sorted(p)
        return self

    def fuzzify(self, df):
        return {v: partition(df[c].values, self.params[v]) for v, c in self.cols.items()}

    def predict(self, df):
        mu = self.fuzzify(df); n = len(df)
        agg = {o: np.zeros((n, len(U))) for o in self.out_mf}
        self.firing_ = []
        for ante, out, cons in self.rules:
            w = np.ones(n)
            for v, term in ante.items(): w = np.minimum(w, mu[v][term])
            self.firing_.append(w)
            agg[out] = np.maximum(agg[out], np.minimum(w[:,None], self.out_mf[out][cons][None,:]))
        res = {}
        for o, a in agg.items():
            s = a.sum(1); res[o] = np.where(s > 0, (a*U).sum(1)/np.maximum(s,1e-12), 0.0)
        return pd.DataFrame({'stress_level': res['stress'], 'exercise_intensity': res['exercise']}, index=df.index)

    def rules_text(self):
        out = []
        for i,(ante,o,c) in enumerate(self.rules,1):
            a = ' AND '.join(f'{k} is {t}' for k,t in ante.items())
            out.append(f'R{i}: IF {a} THEN {"stress" if o=="stress" else "exercise intensity"} is {c}')
        return out

if __name__ == '__main__':
    import os
    w = pd.read_csv(os.path.join(os.path.dirname(__file__),'..','results','windows.csv'))
    m = FuzzyStressExercise().fit(w); p = m.predict(w); w = w.join(p)
    print('anchors:', {k:[round(x,3) for x in v] for k,v in m.params.items()})
    print('\n'.join(m.rules_text()))
    print(w.groupby('label')[['stress_level','exercise_intensity']].median().round(1))
