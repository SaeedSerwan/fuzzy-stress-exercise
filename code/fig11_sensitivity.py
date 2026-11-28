"""Fig 11: architecture sensitivity (design choices + leave-one-rule-out), retro style."""
import glob, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from figures import plt, save
from figures3 import INK, TEAL, NAVY, RUST, MUSTARD, OLIVE, PAPER, retro
V = '../results/v2'
A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{V}/sens_arch_*.csv'))] + [pd.read_csv(f'{V}/sens_cut_2.0_2.5_5.0_8.0.csv'), pd.read_csv(f'{V}/sens_out.csv')]).drop_duplicates('variant').set_index('variant')
B = pd.read_csv(f'{V}/sens_boot.csv').set_index('variant')
P = 'Proposed (triangular, min, max, centroid, median)'
design = [('Gaussian membership', 'Gaussian membership functions', 'gauss'), ('Product AND', 'Product t-norm (AND)', 'prod'),
          ('Bounded-sum aggregation', 'Bounded-sum aggregation', 'sum'), ('Bisector defuzz.', 'Bisector defuzzification', 'bisector'),
          ('Mean-of-max defuzz.', 'Mean-of-maximum defuzzification', 'mom'), ('Mean anchors', 'Mean instead of median anchors', 'mean'),
          ('Vibration > 2.0 Hz', 'Vibration cut-off 2.0 Hz', 'cut2.0'), ('Vibration > 2.5 Hz', 'Vibration cut-off 2.5 Hz', 'cut2.5'),
          ('Vibration > 5.0 Hz', 'Vibration cut-off 5.0 Hz', 'cut5.0'), ('Vibration > 8.0 Hz', 'Vibration cut-off 8.0 Hz', 'cut8.0')]
fig = plt.figure(figsize=(11.6, 5.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.42)
a = fig.add_subplot(gs[0]); retro(a)
y = np.arange(len(design))[::-1]
for yi, (lab, k, bk) in zip(y, design):
    d, lo, hi = B.loc[bk, ['diff', 'lo', 'hi']]; worse = lo > 0; better = hi < 0
    c = RUST if worse else (TEAL if better else NAVY)
    a.plot([lo, hi], [yi, yi], color=c, lw=1.6, solid_capstyle='round'); a.plot(d, yi, 'o', ms=7, color=c, mec=INK, mew=0.7)
    a.text(21.5, yi, f"{A.loc[k,'rho']:.2f}", va='center', ha='center', fontsize=7.6, color=INK)
a.text(21.5, len(design)-0.35, r'$\rho$ int.', ha='center', fontsize=7.6, fontweight='bold')
from matplotlib.lines import Line2D
a.legend([Line2D([],[],marker='o',color=c,mec=INK,ms=6) for c in (TEAL, NAVY, RUST)], ['better (CI below 0)', 'within noise', 'worse (CI above 0)'],
         loc='upper center', bbox_to_anchor=(0.47, 0.985), fontsize=7, framealpha=1, facecolor='white', edgecolor=INK)
a.axvline(0, color=INK, lw=0.9, ls='--'); a.set_yticks(y); a.set_yticklabels([d[0] for d in design], fontsize=8)
a.set_xlim(-4, 24); a.set_ylim(-0.7, len(design)-0.1); a.grid(axis='y', visible=False)
a.set_xlabel('Change in mean misfire, 10–90% sensitivity\n(points vs. proposed, 95% paired CI; lower is better)')
a.set_title('(a) One design choice changed at a time', loc='left', fontsize=10)
a.text(23.6, -0.45, f'Proposed: {A.loc[P,"area"]:.1f}%, ' + r'$\rho$' + f' = {A.loc[P,"rho"]:.2f}', fontsize=7.4, color=INK, ha='right')
b = fig.add_subplot(gs[1])
cols = [('misfire', 'Exercise\nmisfire', -1), ('sens', 'Stress\ncaught', 1), ('rest_fa', 'Rest false\nalarm', -1), ('area', 'Curve\narea', -1),
        ('f1', 'Macro-\nF1', 1), ('rho', r'$\rho$ int.' + '\nvs cadence', 1), ('sprint', 'Sprint >\naerobic', 1)]
rows = [f'Without rule R{i}' for i in range(1, 16)]
base = A.loc[P]; M = np.zeros((15, len(cols))); T = []
for j, (c, _, sgn) in enumerate(cols):
    d = A.loc[rows, c].values - base[c]; scale = {'f1': 0.01, 'rho': 0.02}.get(c, 1.0)
    M[:, j] = np.clip(sgn*d/scale/10, -1, 1)     # +1 = clearly better, -1 = clearly worse (10 points / 0.1 F1 / 0.2 rho)
cm = LinearSegmentedColormap.from_list('retro_div', [RUST, '#e9b48f', PAPER, '#9cc3bd', TEAL])
b.grid(False)
im = b.imshow(M, cmap=cm, norm=TwoSlopeNorm(0, -1, 1), aspect='auto')
for i, r in enumerate(rows):
    for j, (c, _, _) in enumerate(cols):
        v = A.loc[r, c]; s = f'{v:.2f}' if c in ('f1', 'rho') else f'{v:.0f}' if c=='sprint' else f'{v:.1f}'
        b.text(j, i, s, ha='center', va='center', fontsize=6.8, color='white' if abs(M[i, j]) > 0.65 else INK)
b.set_xticks(range(len(cols))); b.set_xticklabels([c[1] for c in cols], fontsize=7.4)
b.set_yticks(range(15)); b.set_yticklabels([f'– R{i}' for i in range(1, 16)], fontsize=7.6)
b.xaxis.tick_top(); b.tick_params(length=0); b.axhline(7.5, color=INK, lw=1.0)
for s in b.spines.values(): s.set_color(INK); s.set_linewidth(0.8)
b.set_title('(b) Leave one rule out (values; colour = change vs. proposed)', loc='left', fontsize=10, pad=34)
bt = '   '.join(f'{c[1].replace("-"+chr(10),"").replace(chr(10)," ")} {base[c[0]]:.2f}' if c[0] in ('f1','rho') else f'{c[1].replace(chr(10)," ")} {base[c[0]]:.1f}' for c in cols)
b.text(-0.5, 15.25, 'Proposed: ' + bt.replace('Sprint > aerobic','Sprint>aer.').replace('Rest false alarm','Rest FA').replace('Exercise misfire','Misfire').replace('MacroF1','Macro-F1'), fontsize=6.6, color=INK, va='top')
cb = fig.colorbar(im, ax=b, fraction=0.035, pad=0.02, ticks=[-1, 0, 1]); cb.ax.set_yticklabels(['worse', 'same', 'better'], fontsize=7.4); cb.outline.set_edgecolor(INK)
save(fig, 'Fig11_sensitivity')
