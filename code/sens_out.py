import numpy as np, pandas as pd, fis, sens_arch as sa
U = fis.U
OUT4 = {'stress': fis.OUT_MF5['stress'], 'exercise': {'None': fis.left(U,0,33), 'Light': fis.tri(U,0,33,67), 'Moderate': fis.tri(U,33,67,100), 'High': fis.right(U,67,100)}}
Base = sa.Var
class V(Base):
    R = None; O = None
    def __init__(self, **kw):
        super().__init__(**kw); self.rules = self.R; self.out_mf = self.O
res = []
for name, rules, om in [('Four-level exercise output (15 rules, R15 -> High)', fis.RULES_V2, OUT4),
                        ('Four-level output, 13 original rules', fis.RULES_V1, OUT4)]:
    V.R, V.O = rules, om; sa.Var = V; res.append(sa.evaluate(name, {}))
sa.Var = Base
d = pd.DataFrame(res); d.to_csv('../results/v2/sens_out.csv', index=False); print(d.round(3).to_string(index=False))
