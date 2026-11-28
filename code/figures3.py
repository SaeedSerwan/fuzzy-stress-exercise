"""Retro-styled Fig 4 and confusion matrix (600 dpi)."""
import os, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from figures import plt, save, R
from figures2 import NAMES, ci

# warm 1970s print palette
INK, TEAL, NAVY, RUST, MUSTARD, OLIVE, PAPER = '#2b2b2b', '#2f6f73', '#24435c', '#b5482a', '#d39b2a', '#6f7d3c', '#fbf7ee'
def retro(ax):
    ax.set_facecolor(PAPER); ax.grid(True, color='#e3dccb', lw=0.6); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_color(INK); s.set_linewidth(0.8)

def boot_sens(o, B=500, seed=0):
    st = o[o.label=='stress']; hit = (st.stress_score>=0.5).groupby(st.subject).agg(['sum','count'])
    rng = np.random.default_rng(seed); idx = np.arange(len(hit)); v = []
    for _ in range(B):
        s = hit.iloc[rng.choice(idx, len(idx))]; v.append(100*s['sum'].sum()/s['count'].sum())
    return 100*hit['sum'].sum()/hit['count'].sum(), *np.percentile(v, [2.5, 97.5])

def fig4():
    keys = sorted(NAMES, key=lambda k: ci.loc[k,'misfire'])
    sens = {k: boot_sens(pd.read_csv(os.path.join(R, f'pred_{k}.csv'))) for k in keys}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.3), gridspec_kw={'width_ratios':[1.3,1]})
    retro(a); retro(b)
    y = np.arange(len(keys))[::-1]
    for yi, k in zip(y, keys):
        ours = k=='Fuzzy_personalised'
        if ours: a.axhspan(yi-0.45, yi+0.45, color='#f1dcc0', lw=0, zorder=0)
        m, lo, hi = ci.loc[k,['misfire','misfire_lo','misfire_hi']]; s, slo, shi = sens[k]
        a.plot([min(m,s), max(m,s)], [yi, yi], color='#b9ae98', lw=2.2, solid_capstyle='round', zorder=1)
        a.plot([lo, hi], [yi+0.13]*2, color=RUST, lw=1.0, zorder=2); a.plot([slo, shi], [yi-0.13]*2, color=TEAL, lw=1.0, zorder=2)
        a.plot(m, yi+0.13, 'o', ms=7.5, color=RUST, mec=INK, mew=0.7, zorder=3)
        a.plot(s, yi-0.13, 'D', ms=6.5, color=TEAL, mec=INK, mew=0.7, zorder=3)
    a.set_yticks(y); a.set_yticklabels([NAMES[k] for k in keys])
    for t, k in zip(a.get_yticklabels(), keys):
        if k=='Fuzzy_personalised': t.set_fontweight('bold'); t.set_color(RUST)
    a.set_xlim(0, 100); a.set_ylim(-0.6, len(keys)-0.4); a.grid(axis='y', visible=False)
    a.set_xlabel('Share of windows (%), 95% CI'); a.set_title('(a) Exercise mistaken for stress vs. stress caught', loc='left')
    a.legend([Line2D([],[],marker='o',ls='-',color=RUST,mec=INK,ms=7), Line2D([],[],marker='D',ls='-',color=TEAL,mec=INK,ms=6)],
             ['Exercise labelled as stress (lower is better)', 'Stress windows detected (higher is better)'],
             loc='upper right', fontsize=7.3, framealpha=1, facecolor='white', edgecolor=INK)

    o = pd.read_csv(os.path.join(R,'pred_Fuzzy_personalised.csv'))
    ae = o[(o.session=='AEROBIC') & (o.level!=92)]
    g = ae.groupby(['subject','level']).exercise_intensity.mean().reset_index().groupby('level').exercise_intensity
    med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
    b.fill_between(med.index, q1, q3, color=MUSTARD, alpha=0.28, lw=0, label='Interquartile range')
    b.plot(med.index, med.values, '-o', color=NAVY, lw=1.8, ms=6, mfc=MUSTARD, mec=NAVY, mew=1.1, label='Aerobic stages (median)')
    def point(xpos, s, c, mk, lab):
        md, lo_, hi_ = s.median(), s.quantile(.25), s.quantile(.75)
        b.plot([xpos, xpos], [lo_, hi_], color=c, lw=1.4); b.plot(xpos, md, mk, ms=8, color=c, mec=INK, mew=0.8, label=lab)
    point(122, o[o.label=='anaerobic'].groupby('subject').exercise_intensity.mean(), RUST, 's', 'Sprints')
    point(47, o[o.label=='rest'].groupby('subject').exercise_intensity.mean(), OLIVE, '^', 'Seated rest')
    point(36, o[o.label=='stress'].groupby('subject').exercise_intensity.mean(), TEAL, 'v', 'Stress tasks')
    b.axvline(53.5, color='#b9ae98', lw=0.8, ls='--'); b.axvline(115.5, color='#b9ae98', lw=0.8, ls='--')
    b.set_xticks([36,47,60,70,80,90,100,110,122]); b.set_xticklabels(['stress','rest','60','70','80','90','100','110','sprint'], fontsize=7.8)
    b.set_xlim(30, 128); b.set_ylim(0, 100); b.set_xlabel('Condition  /  cycling cadence (rpm)'); b.set_ylabel('Exercise-intensity output (0-100)')
    b.set_title('(b) Graded exercise intensity', loc='left')
    b.legend(loc='upper left', fontsize=7.3, facecolor='white', edgecolor=INK)
    fig.tight_layout(w_pad=2.5); save(fig, 'Fig4_results.png')

HEAT = LinearSegmentedColormap.from_list('retroheat', ['#fbf4e4','#f3d9a0','#e7a95a','#cc6a35','#9c3424','#5e1a17'])
def figS1():
    from sklearn.metrics import confusion_matrix
    o = pd.read_csv(os.path.join(R,'pred_Fuzzy_personalised.csv')); L = ['rest','stress','aerobic','anaerobic']
    cm = confusion_matrix(o.label, o.pred, labels=L); cmn = 100*cm/cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.9, 3.9)); ax.grid(False)
    im = ax.imshow(cmn, cmap=HEAT, vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j, i-0.1, f'{cmn[i,j]:.0f}%', ha='center', va='center', fontsize=9.5, fontweight='bold' if i==j else 'normal',
                    color='white' if cmn[i,j] > 55 else INK)
            ax.text(j, i+0.2, f'n = {cm[i,j]}', ha='center', va='center', fontsize=6.8, color='white' if cmn[i,j] > 55 else '#5a5246')
    ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 4), minor=True)
    ax.grid(which='minor', color='white', lw=2); ax.tick_params(which='minor', length=0)
    ax.set_xticks(range(4)); ax.set_xticklabels(L); ax.set_yticks(range(4)); ax.set_yticklabels(L)
    ax.tick_params(top=False, right=False, length=0)
    for s in ax.spines.values(): s.set_color(INK); s.set_linewidth(0.8)
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label('Share of true-class windows (%)', fontsize=8)
    cb.outline.set_linewidth(0.6); cb.ax.tick_params(direction='out', right=True, labelsize=7.5)
    save(fig, 'FigS1_confusion_matrix.png')


def fig8():
    A = pd.read_csv(os.path.join(R,'rule_activation.csv'), index_col=0)
    S = pd.read_csv(os.path.join(R,'anchor_shift.csv'))
    lab = ['still, HR low → stress Low','still, sweat low → stress Low','still, HR med → stress Med','still, sweat med → stress Med',
           'still, HR high → stress High','still, sweat high → stress High','moving → stress Low','moving hard → stress Low',
           'still → exercise None','moving, HR low → ex. Light','moving, HR med → ex. Moderate','moving, HR high → ex. High','moving hard, HR low → ex. Moderate','moving hard, HR med → ex. High','moving hard, HR high → ex. Maximal']
    fig = plt.figure(figsize=(11.2, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.32)
    gl = gs[0].subgridspec(1, 2, width_ratios=[1, 0.035], wspace=0.04); gr = gs[1].subgridspec(2, 1, hspace=0.45)
    a = fig.add_subplot(gl[0]); cax = fig.add_subplot(gl[1])
    im = a.imshow(A.values, cmap=HEAT, vmin=0, vmax=0.8, aspect='auto'); a.grid(False)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            v = A.values[i,j]; a.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7, color='white' if v>0.45 else INK)
    a.set_xticks(np.arange(-.5, 4), minor=True); a.set_yticks(np.arange(-.5, A.shape[0]), minor=True)
    a.grid(which='minor', color='white', lw=1.2); a.tick_params(which='minor', length=0)
    a.axhline(7.5, color=INK, lw=1.2)
    a.set_xticks(range(4)); a.set_xticklabels(['rest','stress','aerobic','sprint']); a.xaxis.set_ticks_position('top')
    a.set_yticks(range(A.shape[0])); a.set_yticklabels([f'R{i+1}: {t}' for i,t in enumerate(lab)], fontsize=7.2)
    a.tick_params(top=False, right=False, left=False, length=0)
    a.set_title('(a) Mean rule firing strength by true class', loc='left', pad=18)
    cb = fig.colorbar(im, cax=cax); cb.set_label('Firing strength', fontsize=8); cb.outline.set_linewidth(0.6); cb.ax.tick_params(labelsize=7, direction='out')
    sty = {'sweat':(TEAL,'D','Rising sweat (relative)'), 'heart':(RUST,'o','HR change'), 'motion':(NAVY,'s','Vibration')}
    b = fig.add_subplot(gr[0]); c = fig.add_subplot(gr[1], sharex=b)
    for ax, col, ttl in [(b,'misfire','(b) Exercise labelled as stress (%)'), (c,'sens','(c) Stress windows detected (%)')]:
        retro(ax)
        for v,(cl,mk,nm) in sty.items():
            g = S[S.input==v]; ax.plot(100*g['shift'], g[col], '-', marker=mk, color=cl, mfc='white' if v!='motion' else cl, mec=cl, ms=5.5, lw=1.5, label=nm)
        ax.axvline(0, color='#b9ae98', lw=0.8, ls='--'); ax.set_title(ttl, loc='left', fontsize=9)
    b.set_ylim(-1, 20); c.set_ylim(20, 50); c.set_xticks([-20,-10,0,10,20]); c.set_xlabel('Shift of the three anchors (% of anchor range)')
    plt.setp(b.get_xticklabels(), visible=False); b.legend(loc='upper left', fontsize=7, facecolor='white', edgecolor=INK)
    save(fig, 'Fig8_rules_robustness.png')

if __name__ == '__main__':
    import sys
    for f in sys.argv[1:] or ['fig4','figS1','fig8']: globals()[f](); print('ok', f)
