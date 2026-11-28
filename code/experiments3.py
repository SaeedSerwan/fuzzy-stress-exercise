"""Rule activation (LOSO) and anchor-shift sensitivity of the fuzzy system."""
import os, numpy as np, pandas as pd, fis
HF = {'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}
R = os.path.join(os.path.dirname(__file__),'..','results')
w = pd.read_csv(os.path.join(R,'windows2.csv')); SUBJ = sorted(w.subject.unique())
CL = ['rest','stress','aerobic','anaerobic']

def rule_activation():
    rows = []
    for s in SUBJ:
        tr, te = w[w.subject!=s], w[w.subject==s]
        m = fis.FuzzyStressExercise(cols=HF).fit(tr); m.predict(te)
        F = np.vstack(m.firing_).T
        rows.append(pd.DataFrame(F, columns=[f'R{i+1}' for i in range(F.shape[1])]).assign(label=te.label.values))
    d = pd.concat(rows)
    mean = d.groupby('label').mean().loc[CL].T
    mean.to_csv(os.path.join(R,'v2','rule_activation.csv')); print(mean.round(2))

def anchor_shift():
    out = []
    for v in ['sweat','heart','motion']:
        for sh in [-0.2,-0.1,0,0.1,0.2]:
            ps = []
            for s in SUBJ:
                tr, te = w[w.subject!=s], w[w.subject==s]
                m = fis.FuzzyStressExercise(cols=HF).fit(tr)
                lo, hi = m.params[v][0], m.params[v][2]
                m.params[v] = [a + sh*(hi-lo) for a in m.params[v]]
                ps.append(te[['label']].join(m.predict(te)))
            p = pd.concat(ps); st = p.stress_level>=50
            out.append(dict(input=v, shift=sh, misfire=100*st[p.label.isin(['aerobic','anaerobic'])].mean(),
                            sens=100*st[p.label=='stress'].mean(), rest_fa=100*st[p.label=='rest'].mean()))
    d = pd.DataFrame(out); d.to_csv(os.path.join(R,'v2','anchor_shift.csv'), index=False); print(d.round(1).to_string())

if __name__ == '__main__':
    rule_activation(); anchor_shift()
