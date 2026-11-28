import numpy as np, pandas as pd
from figures import plt, save
from figures3 import INK, TEAL, NAVY, RUST, MUSTARD, OLIVE, retro
from matplotlib.lines import Line2D
E = '../results/ext'
FS = pd.read_csv(f'{E}/scientisst_false_stress.csv', index_col=0)
WR = pd.read_csv(f'{E}/wrist_windows.csv'); NE = pd.read_csv(f'{E}/noneeg_results.csv').set_index('model')
anc = [-1.58, -0.17, 0.60]
show = ['Fuzzy (ours)', 'XGBoost (tuned) + fuzzy gate', 'MLP (32-16)', 'SVM (RBF)', 'k-NN (k = 15)', 'XGBoost', 'Gaussian NB', 'Logistic regression', 'Decision tree (depth 3)', 'Random forest', 'XGBoost (tuned)']
short = {'Fuzzy (ours)':'Fuzzy (ours)', 'XGBoost (tuned) + fuzzy gate':'XGBoost + fuzzy gate', 'MLP (32-16)':'MLP', 'SVM (RBF)':'SVM', 'k-NN (k = 15)':'k-NN',
         'XGBoost':'XGBoost', 'Gaussian NB':'Naive Bayes', 'Logistic regression':'Logistic regression', 'Decision tree (depth 3)':'Decision tree', 'Random forest':'Random forest', 'XGBoost (tuned)':'XGBoost (tuned)'}
col = lambda k: RUST if k=='Fuzzy (ours)' else (MUSTARD if 'gate' in k else NAVY)
fig = plt.figure(figsize=(14.5, 4.9)); gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.9, 1.15], wspace=0.55)
# (a) ScientISST false stress during movement
a = fig.add_subplot(gs[0]); retro(a)
v = FS.loc[show, 'All movement (per person)'].values; y = np.arange(len(show))[::-1]
a.barh(y, v, color=[col(k) for k in show], edgecolor=INK, lw=0.7, height=0.62)
for yi, vi in zip(y, v): a.text(vi+1.5, yi, f'{vi:.1f}', va='center', fontsize=7.5)
a.set_yticks(y); a.set_yticklabels([short[k] for k in show], fontsize=8); a.set_xlim(0, 110); a.grid(axis='y', visible=False)
a.set_xlabel('Movement windows labelled as stress (%)'); a.set_title('(a) Everyday movement, frozen models\n(ScientISST MOVE, 13 people)', loc='left', fontsize=9.5)
# (b) Wrist PPG vibration per activity
b = fig.add_subplot(gs[1]); retro(b)
acts = ['walk','run','low resistance bike','high resistance bike']; lab = ['Treadmill\nwalk','Treadmill\nrun','Bike,\nlow','Bike,\nhigh']
for i, act in enumerate(acts):
    d = WR.loc[WR.activity==act, 'hf'].values; xs = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(d))
    b.scatter(xs, d, s=10, color=TEAL if 'bike' in act else OLIVE, edgecolor=INK, linewidth=0.3, alpha=0.8, zorder=3)
    b.plot([i-0.28, i+0.28], [np.median(d)]*2, color=INK, lw=2, zorder=4)
for v_, t_, c_ in zip(anc, ['still (main study)', 'aerobic (main study)', 'sprint (main study)'], ['#8a8270', NAVY, RUST]):
    b.axhline(v_, color=c_, lw=0.9, ls='--', zorder=1); b.text(1.5, v_, t_, fontsize=6.8, color=c_, ha='center', va='center', bbox=dict(fc='#fbf7ee', ec='none', pad=1.2), zorder=5)
b.set_xticks(range(4)); b.set_xticklabels(lab, fontsize=8); b.set_xlim(-0.5, 3.5); b.set_ylabel('Wrist vibration (log power > 3.5 Hz)')
b.set_title('(b) Is it the bike? (Wrist PPG,\n8 people)', loc='left', fontsize=9.5)
# (c) Non-EEG curve area
c = fig.add_subplot(gs[2]); retro(c)
ks = [k for k in show if k in NE.index]; ks = sorted(ks, key=lambda k: NE.loc[k,'curve_area']); y = np.arange(len(ks))[::-1]
c.barh(y, NE.loc[ks,'curve_area'].values, color=[col(k) for k in ks], edgecolor=INK, lw=0.7, height=0.62)
for yi, k in zip(y, ks): c.text(NE.loc[k,'curve_area']+1.5, yi, f"{NE.loc[k,'curve_area']:.1f}", va='center', fontsize=7.5)
c.set_yticks(y); c.set_yticklabels([short[k] for k in ks], fontsize=8); c.set_xlim(0, 110); c.grid(axis='y', visible=False)
c.set_xlabel('Mean exercise misfire, 10-90% sensitivity (%)'); c.set_title('(c) Stress and treadmill exercise, rules\nunchanged (Non-EEG, 20 people, LOSO)', loc='left', fontsize=9.5)
save(fig, 'Fig10_external.png')
