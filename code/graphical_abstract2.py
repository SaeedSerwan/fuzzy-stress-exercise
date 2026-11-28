"""Graphical abstract v2: real data only (no icons). 2200 x 1120 px."""
import pickle, numpy as np, pandas as pd, seaborn as sns, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
INK, TEAL, NAVY, RUST, MUSTARD, OLIVE, PAPER = '#2b2b2b', '#2f6f73', '#24435c', '#b5482a', '#d39b2a', '#6f7d3c', '#fbf7ee'
MUTED, GRID = '#6a6253', '#e3dccb'
sns.set_theme(style='ticks', font='Lato', rc={'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
              'text.color': INK, 'axes.linewidth': 0.9, 'axes.facecolor': 'white'})
w = pd.read_csv('../results/windows2.csv'); fz = pickle.load(open('../results/ext/frozen_models.pkl', 'rb'))['fuzzy']
G = pd.read_csv('../results/v2/curve_grid.csv', index_col=0)

fig = plt.figure(figsize=(11, 5.6), dpi=200); fig.patch.set_facecolor('white')
# ---- left text column ----
fig.text(0.035, 0.90, 'Stress or exercise?', fontsize=21, weight='bold')
fig.text(0.035, 0.845, 'A fuzzy system that reads the wrist', fontsize=12.5, color=MUTED)
y = 0.73
for head, body, c in [('Still wrist, rising heart rate and sweat', '→ stress', RUST), ('Vibrating wrist', '→ exercise, not stress', TEAL)]:
    fig.text(0.035, y, head, fontsize=11); fig.text(0.035, y-0.045, body, fontsize=11.5, weight='bold', color=INK); y -= 0.12
fig.text(0.035, 0.455, '15 rules · 12 fitted numbers', fontsize=10.5, color=MUTED)
fig.add_artist(plt.Line2D([0.035, 0.265], [0.405, 0.405], color=GRID, lw=1.2))
y = 0.335
for big, small in [('4.9%', 'of exercise read as stress\n(35 people, unseen in training)'), ('0.4%', 'of everyday movement read as\nstress in an external dataset')]:
    fig.text(0.035, y, big, fontsize=22, weight='bold', color=INK, va='center')
    fig.text(0.125, y, small, fontsize=9.2, color=INK, va='center', linespacing=1.25); y -= 0.135
fig.text(0.035, 0.06, 'Empatica E4 wrist data, PhysioNet', fontsize=8.5, color=MUTED)

# ---- panel A: real windows, with the vibration partition the rules use ----
a = fig.add_axes([0.335, 0.15, 0.30, 0.66])
lo, md, hi = fz.params['motion']; still = (lo+md)/2
a.axhspan(-2.6, still, color='#f6e4d9', lw=0, zorder=0); a.axhspan(md, 1.4, color='#dcebe8', lw=0, zorder=0)
a.axhline(still, color=RUST, lw=0.9, ls=(0, (4, 3)), zorder=1); a.axhline(md, color=TEAL, lw=0.9, ls=(0, (4, 3)), zorder=1)
ex = w[w.label.isin(['aerobic', 'anaerobic'])]; st = w[w.label=='stress']
for d, c in [(st, RUST), (ex, TEAL)]:
    d = d[(d.d_hr.between(-15, 45)) & (d.hf.between(-2.6, 1.4))]
    a.scatter(d.d_hr, d.hf, s=3, color=c, alpha=0.28, lw=0, rasterized=True, zorder=2)
    sns.kdeplot(x=d.d_hr, y=d.hf, levels=[0.3, 0.7], color=c, linewidths=1.6, ax=a, zorder=3)
a.text(44, -2.45, 'wrist still: stress rules fire', color=RUST, fontsize=9, ha='right', va='bottom', style='italic')
a.text(44, 1.3, 'wrist vibrating: exercise rules fire', color=TEAL, fontsize=9, ha='right', va='top', style='italic')
a.text(18, -1.6, 'Stress\ntasks', color=RUST, fontsize=11, weight='bold', va='center', linespacing=1.0)
a.text(24, 0.98, 'Cycling', color=TEAL, fontsize=11, weight='bold', va='center')
a.set_xlim(-15, 45); a.set_ylim(-2.6, 1.4); a.set_xlabel('Heart-rate rise above rest (bpm)', fontsize=10); a.set_ylabel('Wrist vibration (log power)', fontsize=10)
a.set_title('Both raise arousal; the wrist differs', loc='left', fontsize=12.5, weight='bold', pad=26)
a.text(0, 1.025, 'Every 30-s window from 35 adults', transform=a.transAxes, fontsize=8.8, color=MUTED)

# ---- panel B: operating curves ----
b = fig.add_axes([0.705, 0.15, 0.20, 0.66])
std = ['MLP', 'Logistic regression', 'k-NN', 'XGBoost-9', 'Random forest', 'SVM', 'XGBoost-9 (tuned)', 'Random forest (tuned)', 'SVM (tuned)']
x = G.index.values
for k in std: b.plot(x, G[k], color='#b8b2a6', lw=1.0)
b.plot(x, G['XGBoost-9 (tuned) + fuzzy gate'], color=TEAL, lw=2.2)
b.plot(x, G['Fuzzy (ours)'], color=RUST, lw=2.8)
b.text(91.5, 95, '9 machine-\nlearning\ndetectors', color=MUTED, fontsize=9, va='top', clip_on=False, linespacing=1.05)
b.text(91.5, G['Fuzzy (ours)'].iloc[-1]+1, 'Fuzzy\nsystem', color=RUST, fontsize=10, weight='bold', va='center', clip_on=False, linespacing=1.0)
b.text(91.5, G['XGBoost-9 (tuned) + fuzzy gate'].iloc[-1]-6, 'XGBoost\n+ fuzzy\ngate', color=TEAL, fontsize=9.5, weight='bold', va='center', clip_on=False, linespacing=1.0)
b.set_xlim(10, 90); b.set_ylim(0, 100); b.set_xlabel('Stress windows caught (%)', fontsize=10); b.set_ylabel('Exercise read as stress (%)', fontsize=10)
b.set_title('Less exercise read as stress', loc='left', fontsize=12.5, weight='bold', pad=26)
b.text(0, 1.025, 'Leave-one-person-out, 35 adults', transform=b.transAxes, fontsize=8.8, color=MUTED)
for ax in (a, b): ax.tick_params(labelsize=8.5); sns.despine(ax=ax)
b.grid(True, color=GRID, lw=0.6); b.set_axisbelow(True)
fig.savefig('../figures/graphical_abstract.png', dpi=200, facecolor='white'); print('ok')
