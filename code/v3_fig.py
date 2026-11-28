import numpy as np, pandas as pd
from figures import plt, save
from figures3 import INK, TEAL, NAVY, RUST, MUSTARD, OLIVE, retro
V='../results/v2'
# extra operating curves
oc = pd.read_csv(f'{V}/operating_curves.csv'); oc = oc[~oc.model.isin(['TunedXGB9','HybridXGB9'])]; rows=[]
for k,f in [('TunedXGB9','pred_tuned_XGB9'),('HybridXGB9','hybrid_tuned_XGB9')]:
    o = pd.read_csv(f'{V}/{f}.csv')
    for t in np.round(np.arange(0,1.0001,0.01),2):
        st = o.stress_score>=t; rows.append(dict(model=k, thr=t, sens=100*st[o.label=='stress'].mean(), misfire=100*st[o.label.isin(['aerobic','anaerobic'])].mean(), rest_fa=100*st[o.label=='rest'].mean()))
pd.concat([oc, pd.DataFrame(rows)]).to_csv(f'{V}/operating_curves.csv', index=False)
# Figure 9: curve area with CIs
A = pd.read_csv(f'{V}/curve_area.csv')
grp = lambda m: 'ours' if m.startswith('Fuzzy') else ('hyb' if 'fuzzy gate' in m else ('c4' if '[4-class]' in m else ('tuned' if 'tuned' in m else 'plain')))
order = ['ours','hyb','c4','tuned','plain']; A['g'] = A.model.map(grp); A['o'] = A.g.map({g:i for i,g in enumerate(order)})
A = A.sort_values(['o','area'], ascending=[True, True]).reset_index(drop=True)
col = {'ours':RUST, 'hyb':MUSTARD, 'c4':OLIVE, 'tuned':NAVY, 'plain':TEAL}; lab = {'ours':'Fuzzy system (ours)', 'hyb':'ML detector + fuzzy vibration gate', 'c4':'ML four-class model (trained with exercise labels)', 'tuned':'ML detector, tuned (nested)', 'plain':'ML detector, default settings'}
fig, ax = plt.subplots(figsize=(8.4, 7.6)); retro(ax)
y = np.arange(len(A))[::-1]
for yi, r in zip(y, A.itertuples()):
    ax.plot([r.lo, r.hi], [yi, yi], color=col[r.g], lw=1.4); ax.plot(r.area, yi, 'o' if r.g!='ours' else 'D', ms=8 if r.g=='ours' else 7, color=col[r.g], mec=INK, mew=0.7)
    ax.text(r.hi+1.2, yi, f'{r.area:.1f}', va='center', fontsize=7.5, color='#3a3a3a')
f = A.loc[A.model=='Fuzzy (ours)','area'].iloc[0]; ax.axvline(f, color=RUST, lw=0.9, ls='--', zorder=0)
ax.set_yticks(y); ax.set_yticklabels([m.replace(' [4-class]',', four-class') for m in A.model], fontsize=8)
for t, g in zip(ax.get_yticklabels(), A.g):
    if g=='ours': t.set_color(RUST)
ax.set_xlim(0, 100); ax.set_ylim(-0.7, len(A)-0.3); ax.grid(axis='y', visible=False)
ax.set_xlabel('Mean exercise misfire over 10-90% stress sensitivity (%), 95% CI  (lower is better)')
from matplotlib.lines import Line2D
ax.legend([Line2D([],[],marker='D' if g=='ours' else 'o', ls='-', color=col[g], mec=INK, ms=6) for g in order], [lab[g] for g in order], loc='upper right', fontsize=7.5, facecolor='white', edgecolor=INK)
fig.tight_layout(); save(fig, 'Fig9_curve_area.png')
print(A[['model','area','lo','hi']].round(1).to_string(index=False))
