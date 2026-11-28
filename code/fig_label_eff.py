"""Label efficiency figure (retro style)."""
import numpy as np, pandas as pd
from figures import plt, save
from figures3 import INK, TEAL, NAVY, RUST, MUSTARD, OLIVE, retro
d = pd.read_csv('../results/label_eff_all.csv')
S = {'Fuzzy': ('Fuzzy system (ours)', RUST, 'D', '-'), 'LR': ('Logistic regression, four-class', TEAL, 'o', '--'),
     'XGB': ('XGBoost, four-class', NAVY, 's', '-.'), 'RF': ('Random forest, four-class', OLIVE, '^', ':'), 'MLP': ('MLP, four-class', MUSTARD, 'v', (0,(5,2,1,2)))}
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0)); ks = sorted(d.k.unique()); x = np.arange(len(ks))
for ax, col, yl, ttl in [(axs[0], 'area', 'Mean exercise misfire, 10–90% sensitivity (%)', '(a) Whole operating curve'),
                          (axs[1], 'misfire', 'Exercise windows labelled as stress (%)', '(b) Default threshold (0.5)')]:
    retro(ax)
    for m, (lab, c, mk, ls) in S.items():
        g = d[d.model==m].groupby('k')[col]; mu, lo, hi = g.mean().reindex(ks), g.min().reindex(ks), g.max().reindex(ks)
        ax.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0)
        ax.plot(x, mu, color=c, ls=ls, lw=2.6 if m=='Fuzzy' else 1.6, marker=mk, ms=7 if m=='Fuzzy' else 5.5, mec=INK, mew=0.6, label=lab, zorder=5 if m=='Fuzzy' else 3)
    ax.set_xticks(x); ax.set_xticklabels([str(k) if k < 26 else '26\n(≈all)' for k in ks]); ax.set_xlabel('Training people with labelled exercise sessions')
    ax.set_ylabel(yl); ax.set_title(ttl, loc='left')
axs[0].set_ylim(0, 75); axs[1].set_ylim(0, 30)
axs[0].legend(loc='upper right', fontsize=7.6, facecolor='white', edgecolor=INK, framealpha=1)
fig.tight_layout(); save(fig, 'Fig12_label_efficiency.png')
