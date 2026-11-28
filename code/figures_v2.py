"""All figures for the vibration-based fuzzy system (retro palette, 600 dpi)."""
import os, sys, json, numpy as np, pandas as pd, fis
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
import figures as Fg
from figures import plt, save, PARULA, MFC
from figures3 import INK, TEAL, NAVY, RUST, MUSTARD, OLIVE, PAPER, retro, HEAT
V = '../results/v2'; PLUM, GREY, LRUST = '#7a4e7e', '#6b6b6b', '#d9937a'
w = pd.read_csv('../results/windows2.csv')
HF = {'sweat':'sweat_rel','heart':'d_hr','motion':'hf'}
model = fis.FuzzyStressExercise(cols=HF).fit(w)
NAMES = {'Fuzzy_vibration':'Fuzzy system (ours)','MLP':'MLP (32-16)','SVM':'SVM (RBF)','kNN':'k-NN (k = 15)','XGB9':'XGBoost, 9 features',
         'XGB3':'XGBoost, 3 features','NB':'Gaussian NB','RF':'Random forest','DT':'Decision tree (depth 3)','LR':'Logistic regression',
         'Fuzzy_swing':'Fuzzy, swing-based movement','Fuzzy_no_movement':'Fuzzy, no movement input'}
CURVE_NAMES = {'HybridXGB9':'XGBoost-9 (tuned) + fuzzy gate'}
CI = {k: json.load(open(f'{V}/ci_{k}.json')) for k in NAMES}

def fig1():
    fig, ax = plt.subplots(figsize=(10, 2.5)); ax.set_xlim(0, 100); ax.set_ylim(-1.5, 25); ax.axis('off')
    def block(x, y, wd, h, title, sub, shade='white'):
        ax.add_patch(Rectangle((x+0.5, y-0.7), wd, h, fc='#9a9a9a', ec='none'))
        ax.add_patch(Rectangle((x, y), wd, h, fc=shade, ec='black', lw=1))
        ax.text(x+wd/2, y+h*0.72, title, ha='center', va='center', weight='bold', fontsize=9.5)
        ax.text(x+wd/2, y+h*0.32, sub, ha='center', va='center', fontsize=8.2, linespacing=1.3)
    block(1, 7, 15.5, 15, 'Wrist wearable', 'EDA · heart rate\naccelerometer')
    block(21, 7, 15.5, 15, '30-s windows', 'baseline-relative\nfeatures')
    block(41, 7, 15.5, 15, '3 inputs', 'rising sweat\nheart-rate change\nwrist vibration')
    block(61, 7, 15.5, 15, 'Fuzzy inference', 'Mamdani, 15 rules\nLow / Medium / High', '#f6e3c4')
    block(82, 15.5, 17, 7.5, 'Stress level', '0–100'); block(82, 4.5, 17, 7.5, 'Exercise intensity', '0–100')
    for x in (16.5, 36.5, 56.5): ax.add_patch(FancyArrowPatch((x, 14.5), (x+4.3, 14.5), arrowstyle='-|>', mutation_scale=10, color='black', lw=1))
    for y in (19.25, 8.25): ax.add_patch(FancyArrowPatch((76.5, 14.5), (81.8, y), arrowstyle='-|>', mutation_scale=10, color='black', lw=1))
    ax.text(68.75, 2.6, 'Key idea: HR and sweat up + wrist still → stress\nHR and sweat up + wrist vibrating → exercise', ha='center', va='center', fontsize=7.8, linespacing=1.4)
    ax.text(90.5, 0.6, 'context input for an\nartificial pancreas controller', ha='center', va='center', fontsize=7.8, style='italic', linespacing=1.3)
    save(fig, 'Fig1_workflow.png')

def fig2():
    specs = [('sweat', 1, 'Rising sweat (% of resting level per min)', (-15, 30)), ('heart', 1, 'Heart-rate change from baseline (bpm)', (-15, 45)),
             ('motion', 1, 'Wrist vibration (log power > 3.5 Hz)', (-2.6, 1.3))]
    names = {'sweat':'sweat','heart':'heart','motion':'vibration'}
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for ax, (v, k, lab, lim) in zip(axes, specs):
        x = np.linspace(*lim, 800); p = np.array(model.params[v])*k
        for (term, y), c, peak in zip(fis.partition(x, p).items(), MFC, [lim[0]+0.04*(lim[1]-lim[0]), p[1], lim[1]-0.04*(lim[1]-lim[0])]):
            ax.plot(x, y, color=c); ax.text(peak, 1.06, term, color=c, ha='left' if term=='Low' else ('right' if term=='High' else 'center'), va='bottom', fontsize=8.5)
        ax.set_xlim(*lim); ax.set_ylim(-0.02, 1.22); ax.set_yticks([0, .5, 1]); ax.set_xlabel(lab); ax.set_title(f'input: "{names[v]}"', fontsize=9, weight='normal')
    axes[0].set_ylabel('Degree of membership'); fig.tight_layout(w_pad=2); save(fig, 'Fig2_membership_functions.png')

def fig3():
    hr = np.linspace(-10, 40, 31); mo = np.linspace(-2.4, 1.0, 31); H, M = np.meshgrid(hr, mo)
    sweat = w.loc[w.label=='stress','sweat_rel'].median()
    P = model.predict(pd.DataFrame({'sweat_rel': sweat, 'd_hr': H.ravel(), 'hf': M.ravel()}))
    fig = plt.figure(figsize=(10.5, 4.3))
    for i,(col, title) in enumerate([('stress_level','Stress level'), ('exercise_intensity','Exercise intensity')]):
        ax = fig.add_axes([0.0 + 0.46*i, 0.07, 0.46, 0.86], projection='3d'); Z = P[col].values.reshape(H.shape)
        ax.plot_surface(H, M, Z, cmap=PARULA, vmin=0, vmax=100, rstride=1, cstride=1, edgecolor='black', linewidth=0.25, antialiased=True, shade=False)
        ax.set_xlabel('Heart-rate change (bpm)', labelpad=6); ax.set_ylabel('Wrist vibration (log power)', labelpad=8)
        ax.set_zlabel(title, labelpad=6); ax.set_zlim(0, 100); ax.view_init(elev=28, azim=-37.5)
        ax.set_box_aspect(None, zoom=0.82); ax.set_yticks([-2, -1, 0, 1]); ax.set_xticks([-10, 0, 10, 20, 30, 40])
        ax.set_title(('(a) ' if i==0 else '(b) ') + title, pad=0)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor('white'); a.pane.set_edgecolor('#262626'); a._axinfo['grid'].update(color='#d0d0d0', linewidth=0.5); a._axinfo['tick'].update(inward_factor=0.2, outward_factor=0)
    fig.text(0.5, 0.02, 'Rising sweat fixed at the median of stress windows', ha='center', fontsize=8)
    save(fig, 'Fig3_decision_surfaces.png', tight=False)

def fig4():
    keys = sorted(NAMES, key=lambda k: CI[k]['misfire'])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.5), gridspec_kw={'width_ratios':[1.3,1]}); retro(a); retro(b)
    y = np.arange(len(keys))[::-1]
    for yi, k in zip(y, keys):
        c = CI[k]
        if k=='Fuzzy_vibration': a.axhspan(yi-0.45, yi+0.45, color='#f1dcc0', lw=0, zorder=0)
        a.plot([min(c['misfire'],c['sens']), max(c['misfire'],c['sens'])], [yi, yi], color='#b9ae98', lw=2.2, solid_capstyle='round', zorder=1)
        a.plot([c['misfire_lo'], c['misfire_hi']], [yi+0.13]*2, color=RUST, lw=1.0, zorder=2); a.plot([c['sens_lo'], c['sens_hi']], [yi-0.13]*2, color=TEAL, lw=1.0, zorder=2)
        a.plot(c['misfire'], yi+0.13, 'o', ms=7.5, color=RUST, mec=INK, mew=0.7, zorder=3); a.plot(c['sens'], yi-0.13, 'D', ms=6.5, color=TEAL, mec=INK, mew=0.7, zorder=3)
    a.set_yticks(y); a.set_yticklabels([NAMES[k] for k in keys])
    for t, k in zip(a.get_yticklabels(), keys):
        if k=='Fuzzy_vibration': t.set_fontweight('bold'); t.set_color(RUST)
    a.set_xlim(0, 100); a.set_ylim(-0.6, len(keys)-0.4); a.grid(axis='y', visible=False)
    a.set_xlabel('Share of windows (%), 95% CI'); a.set_title('(a) Exercise mistaken for stress vs. stress caught', loc='left')
    a.legend([Line2D([],[],marker='o',ls='-',color=RUST,mec=INK,ms=7), Line2D([],[],marker='D',ls='-',color=TEAL,mec=INK,ms=6)],
             ['Exercise labelled as stress (lower is better)', 'Stress windows detected (higher is better)'], loc='upper right', fontsize=7.3, facecolor='white', edgecolor=INK)
    o = pd.read_csv(f'{V}/pred_Fuzzy_vibration.csv'); ae = o[(o.session=='AEROBIC') & (o.level!=92)]
    g = ae.groupby(['subject','level']).exercise_intensity.mean().reset_index().groupby('level').exercise_intensity
    med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
    b.fill_between(med.index, q1, q3, color=MUSTARD, alpha=0.28, lw=0, label='Interquartile range')
    b.plot(med.index, med.values, '-o', color=NAVY, lw=1.8, ms=6, mfc=MUSTARD, mec=NAVY, mew=1.1, label='Aerobic stages (median)')
    def point(xpos, s, c, mk, lab):
        b.plot([xpos, xpos], [s.quantile(.25), s.quantile(.75)], color=c, lw=1.4); b.plot(xpos, s.median(), mk, ms=8, color=c, mec=INK, mew=0.8, label=lab)
    point(122, o[o.label=='anaerobic'].groupby('subject').exercise_intensity.mean(), RUST, 's', 'Sprints')
    point(47, o[o.label=='rest'].groupby('subject').exercise_intensity.mean(), OLIVE, '^', 'Seated rest')
    point(36, o[o.label=='stress'].groupby('subject').exercise_intensity.mean(), TEAL, 'v', 'Stress tasks')
    b.axvline(53.5, color='#b9ae98', lw=0.8, ls='--'); b.axvline(115.5, color='#b9ae98', lw=0.8, ls='--')
    b.set_xticks([36,47,60,70,80,90,100,110,122]); b.set_xticklabels(['stress','rest','60','70','80','90','100','110','sprint'], fontsize=7.8)
    b.set_xlim(30, 128); b.set_ylim(0, 100); b.set_xlabel('Condition  /  cycling cadence (rpm)'); b.set_ylabel('Exercise-intensity output (0-100)')
    b.set_title('(b) Graded exercise intensity', loc='left'); b.legend(loc='upper left', fontsize=7.3, facecolor='white', edgecolor=INK)
    fig.tight_layout(w_pad=2.5); save(fig, 'Fig4_results.png')

def fig5():
    oc = pd.read_csv(f'{V}/operating_curves.csv')
    show = [('Fuzzy_vibration', RUST, '-', 'o', 2.4), ('Fuzzy_swing', LRUST, '--', 'o', 1.3), ('XGB9', NAVY, '--', 's', 1.3), ('RF', OLIVE, '-.', '^', 1.3),
            ('SVM', TEAL, ':', 'D', 1.5), ('MLP', MUSTARD, '--', 'v', 1.3), ('kNN', PLUM, '-.', 'P', 1.3), ('LR', GREY, ':', 'x', 1.3), ('HybridXGB9', '#8a6d1f', '-', 'h', 1.8)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.1)); retro(a); retro(b)
    for k, c, ls, mk, lw in show:
        g = oc[oc.model==k].sort_values('thr'); z = 4 if k=='Fuzzy_vibration' else 2
        a.plot(g.sens, g.misfire, color=c, ls=ls, lw=lw, label=NAMES.get(k, CURVE_NAMES.get(k, k)), zorder=z); a.plot(g.sens.iloc[::10], g.misfire.iloc[::10], ls='none', marker=mk, ms=4.5, color=c, mfc='white', mec=c, zorder=z)
        b.plot(g.rest_fa, g.sens, color=c, ls=ls, lw=lw, zorder=z); b.plot(g.rest_fa.iloc[::10], g.sens.iloc[::10], ls='none', marker=mk, ms=4.5, color=c, mfc='white', mec=c, zorder=z)
    a.set_xlim(0,100); a.set_ylim(0,100); a.set_xlabel('Stress windows detected (%)'); a.set_ylabel('Exercise windows labelled as stress (%)')
    a.set_title('(a) Sensitivity vs. exercise misfire (lower is better)', loc='left', fontsize=9.5)
    b.plot([0,100],[0,100], color='#b9ae98', lw=0.8); b.axvline(10, color='#b9ae98', lw=0.9, ls='--'); b.text(11, 4, 'rest false alarms = 10%', fontsize=7, color='#5a5246')
    b.set_xlim(0,100); b.set_ylim(0,100); b.set_xlabel('Rest windows labelled as stress (%)'); b.set_ylabel('Stress windows detected (%)')
    b.set_title('(b) Stress vs. rest (ROC)', loc='left', fontsize=9.5); a.legend(loc='upper left', fontsize=7, facecolor='white', edgecolor=INK)
    fig.tight_layout(w_pad=2.5); save(fig, 'Fig5_tradeoff.png')

def fig6(subj='S04'):
    o = pd.read_csv(f'{V}/pred_Fuzzy_vibration.csv', parse_dates=['t'])
    fig, axes = plt.subplots(4, 2, figsize=(10.5, 6.4), sharex='col', gridspec_kw={'height_ratios':[1,1,1,1.3]})
    for j, sess in enumerate(['STRESS','AEROBIC']):
        d = o[(o.subject==subj) & (o.session==sess)].sort_values('t').reset_index(drop=True); x = (d.t - d.t.iloc[0]).dt.total_seconds()/60
        for i,(c,k,lab,col) in enumerate([('sweat_rel', 1, 'Rising sweat\n(%/min)', OLIVE), ('d_hr', 1, 'HR change\n(bpm)', RUST), ('hf', 1, 'Vibration\n(log power)', NAVY)]):
            retro(axes[i,j]); axes[i,j].plot(x, d[c]*k, '.-', color=col, ms=3, lw=0.9)
            if j==0: axes[i,j].set_ylabel(lab, fontsize=8)
        ax = axes[3,j]; retro(ax)
        ax.plot(x, d.stress_level, '-o', color=RUST, ms=3, lw=1.3, mfc='white', label='Stress level'); ax.plot(x, d.exercise_intensity, '-s', color=TEAL, ms=3, lw=1.3, mfc='white', label='Exercise intensity')
        ax.set_ylim(-3, 103); ax.set_xlabel('Time within labelled stages (min)')
        if j==0: ax.set_ylabel('Fuzzy outputs'); ax.legend(loc='upper left', fontsize=7, ncol=2, facecolor='white', edgecolor=INK)
        for st, g in d.groupby('stage', sort=False):
            xs = x[g.index]
            for axx in axes[:,j]:
                if sess=='STRESS' and g.label.iloc[0]=='stress': axx.axvspan(xs.min()-0.25, xs.max()+0.25, color='#f1dcc0', alpha=0.8, lw=0, zorder=0)
            lab = {'Real Opinion':'Op1','Opposite Opinion':'Op2','Subtract':'Sub'}.get(st, st.replace('First ','').replace('Second ','')) if sess=='STRESS' else st.replace(' rpm','')
            axes[0,j].text((xs.min()+xs.max())/2, 1.02, lab, transform=axes[0,j].get_xaxis_transform(), ha='center', fontsize=6.5)
        axes[0,j].set_title(('(a) Stress session' if j==0 else '(b) Aerobic session, cadence in rpm'), pad=14, loc='left')
    fig.align_ylabels(axes[:,0]); fig.tight_layout(h_pad=0.6, w_pad=2); save(fig, 'Fig6_example_participant.png')

def figS1():
    from sklearn.metrics import confusion_matrix
    o = pd.read_csv(f'{V}/pred_Fuzzy_vibration.csv'); L = ['rest','stress','aerobic','anaerobic']
    cm = confusion_matrix(o.label, o.pred, labels=L); cmn = 100*cm/cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.9, 3.9)); ax.grid(False); im = ax.imshow(cmn, cmap=HEAT, vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j, i-0.1, f'{cmn[i,j]:.0f}%', ha='center', va='center', fontsize=9.5, fontweight='bold' if i==j else 'normal', color='white' if cmn[i,j] > 55 else INK)
            ax.text(j, i+0.2, f'n = {cm[i,j]}', ha='center', va='center', fontsize=6.8, color='white' if cmn[i,j] > 55 else '#5a5246')
    ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 4), minor=True); ax.grid(which='minor', color='white', lw=2); ax.tick_params(which='minor', length=0)
    ax.set_xticks(range(4)); ax.set_xticklabels(L); ax.set_yticks(range(4)); ax.set_yticklabels(L); ax.tick_params(top=False, right=False, length=0)
    for s in ax.spines.values(): s.set_color(INK); s.set_linewidth(0.8)
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label('Share of true-class windows (%)', fontsize=8); cb.outline.set_linewidth(0.6); cb.ax.tick_params(direction='out', labelsize=7.5)
    save(fig, 'FigS1_confusion_matrix.png')

def fig8():
    import figures3 as F3
    F3.R = V; F3.fig8()

if __name__ == '__main__':
    for f in sys.argv[1:] or ['fig1','fig2','fig3','fig4','fig5','fig6','figS1','fig8']: globals()[f](); print('ok', f, flush=True)
