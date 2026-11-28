"""Data-driven fuzzy baseline: Wang-Mendel rule generation on the same partitions (anchors) as the proposed system.
(a) rules learned from the stress session only (rest vs stress), as a conventional detector would be trained;
(b) rules learned from all four classes. Same Mamdani inference (min, max, centroid)."""
import sys, numpy as np, pandas as pd, fis, sens_arch as sa
STRESS_T = {'rest':'Low', 'stress':'High', 'aerobic':'Low', 'anaerobic':'Low'}
EX_T = {'rest':'None', 'stress':'None', 'aerobic':'High', 'anaerobic':'Maximal'}
TERMS = ['Low','Medium','High']
class WM(sa.Var):
    data = 'all'
    def fit(self, df):
        super().fit(df)                                    # anchors exactly as in the proposed system
        d = df if self.data=='all' else df[df.session=='STRESS']
        mu = {v: fis.partition(d[c].values, self.params[v]) for v, c in self.cols.items()}
        best = {}
        for o, tmap in [('stress', STRESS_T), ('exercise', EX_T)]:
            cons = d.label.map(tmap).values
            idx = {v: np.argmax(np.column_stack([mu[v][t] for t in TERMS]), 1) for v in self.cols}
            deg = np.prod([np.column_stack([mu[v][t] for t in TERMS]).max(1) for v in self.cols], axis=0)
            for i in range(len(d)):
                key = (o,) + tuple(TERMS[idx[v][i]] for v in ['sweat','heart','motion'])
                if key not in best or deg[i] > best[key][0]: best[key] = (deg[i], cons[i])
        self.rules = [({'sweat':k[1], 'heart':k[2], 'motion':k[3]}, k[0], c) for k, (dg, c) in best.items()]
        self.n_rules = len(self.rules); return self
if __name__ == '__main__':
    res = []
    for data in sys.argv[1:]:
        WM.data = data; Base = sa.Var; sa.Var = WM
        r = sa.evaluate(f'Wang-Mendel rules learned from {"the stress session" if data=="stress" else "all four classes"}', {}); sa.Var = Base
        m = WM(cols=sa.HF).fit(sa.w); r['n_rules_full_data'] = m.n_rules; res.append(r); print(r, flush=True)
        print([x for x in m.rules if x[1]=='stress'], flush=True)
    pd.DataFrame(res).to_csv(f'../results/wang_mendel_{"_".join(sys.argv[1:])}.csv', index=False)
