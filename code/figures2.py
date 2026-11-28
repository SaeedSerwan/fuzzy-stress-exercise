"""Revision figures (MATLAB style, 600 dpi)."""
import os, numpy as np, pandas as pd
import figures as Fg
from figures import plt, save, M_BLUE, M_ORANGE, M_PURPLE, M_CYAN, M_RED, R, F
M_GREEN, M_YELLOW = '#77AC30', '#EDB120'
ci = pd.read_csv(os.path.join(R,'bootstrap_ci.csv'), index_col=0)
NAMES = {'Fuzzy_personalised':'Fuzzy system (ours)', 'MLP_32-16_3_features':'MLP (32-16)', 'SVM_RBF_3_features':'SVM (RBF)',
         'k-NN_k15_3_features':'k-NN (k = 15)', 'XGBoost_8_features':'XGBoost, 8 features', 'XGBoost_3_features':'XGBoost, 3 features',
         'Gaussian_NB_3_features':'Gaussian NB', 'Random_Forest_3_features':'Random forest', 'Decision_tree_depth_3_3_features':'Decision tree (depth 3)',
         'Logistic_Regression_3_features':'Logistic regression', 'Fuzzy_no_motion_input':'Fuzzy, no movement input'}

def fig4():
    T = pd.concat([pd.read_csv(os.path.join(R,'main_table.csv'), index_col=0)])
    sens = {}
    for k in NAMES:
        o = pd.read_csv(os.path.join(R, f'pred_{k}.csv')); sens[k] = 100*(o.loc[o.label=='stress','stress_score']>=0.5).mean()
    keys = sorted(NAMES, key=lambda k: ci.loc[k,'misfire'])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={'width_ratios':[1.25,1]})
    y = np.arange(len(keys))[::-1]
    v = np.array([ci.loc[k,'misfire'] for k in keys]); lo = np.array([ci.loc[k,'misfire_lo'] for k in keys]); hi = np.array([ci.loc[k,'misfire_hi'] for k in keys])
    a.barh(y, v, height=0.6, color=[M_ORANGE if k=='Fuzzy_personalised' else M_BLUE for k in keys], edgecolor='black', linewidth=0.6)
    a.errorbar(v, y, xerr=[v-lo, hi-v], fmt='none', ecolor='black', elinewidth=0.8, capsize=2.5)
    for yi, k, vi, h in zip(y, keys, v, hi):
        a.text(h+2, yi, f'{vi:.1f}%  (sens. {sens[k]:.0f}%)', va='center', fontsize=7.5)
    a.set_yticks(y); a.set_yticklabels([NAMES[k] for k in keys]); a.set_xlim(0, 120); a.set_xticks([0,20,40,60,80,100])
    a.set_ylim(-0.6, len(keys)-0.4); a.grid(axis='y', visible=False)
    a.set_xlabel('Exercise windows labelled as stress (%), 95% CI'); a.set_title('(a) Exercise mistaken for stress')
    o = pd.read_csv(os.path.join(R,'pred_Fuzzy_personalised.csv'))
    ae = o[(o.session=='AEROBIC') & (o.level!=92)]
    g = ae.groupby(['subject','level']).exercise_intensity.mean().reset_index().groupby('level').exercise_intensity
    med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
    b.errorbar(med.index, med.values, yerr=[med-q1, q3-med], color=M_PURPLE, marker='o', ms=5, mfc='white', capsize=3, elinewidth=0.8, label='Aerobic stages')
    def point(xpos, s, c, mk, lab):
        b.errorbar([xpos], [s.median()], yerr=[[s.median()-s.quantile(.25)],[s.quantile(.75)-s.median()]], fmt=mk, color=c, ms=6, mfc='white', capsize=3, elinewidth=0.8, label=lab)
    point(122, o[o.label=='anaerobic'].groupby('subject').exercise_intensity.mean(), M_CYAN, 's', 'Sprints')
    point(48, o[o.label=='rest'].groupby('subject').exercise_intensity.mean(), M_BLUE, '^', 'Seated rest')
    point(35, o[o.label=='stress'].groupby('subject').exercise_intensity.mean(), M_ORANGE, 'v', 'Stress tasks')
    b.set_xticks([35,48,60,70,80,90,100,110,122]); b.set_xticklabels(['stress','rest','60','70','80','90','100','110','sprint'], fontsize=7.5)
    b.set_xlim(28, 128); b.set_ylim(0, 100); b.set_xlabel('Condition / cycling cadence (rpm)'); b.set_ylabel('Exercise intensity output')
    b.set_title('(b) Graded exercise intensity'); b.legend(loc='upper left', fontsize=7)
    fig.tight_layout(w_pad=2.5); save(fig, 'Fig4_results.png')

def fig5():
    oc = pd.read_csv(os.path.join(R,'operating_curves.csv'))
    show = [('Fuzzy_personalised', M_ORANGE, '-', 'o'), ('XGBoost_8_features', M_BLUE, '--', 's'), ('Random_Forest_3_features', M_PURPLE, '-.', '^'),
            ('SVM_RBF_3_features', M_CYAN, ':', 'D'), ('MLP_32-16_3_features', M_RED, '--', 'v'), ('k-NN_k15_3_features', M_GREEN, '-.', 'P'),
            ('Logistic_Regression_3_features', '#555555', ':', 'x')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    for k, c, ls, mk in show:
        g = oc[oc.model==k].sort_values('thr')
        lw = 2.2 if k=='Fuzzy_personalised' else 1.2
        a.plot(g.sens, g.misfire, color=c, ls=ls, lw=lw, label=NAMES[k], zorder=3 if k=='Fuzzy_personalised' else 2)
        a.plot(g.sens.iloc[::10], g.misfire.iloc[::10], ls='none', marker=mk, ms=4, color=c, mfc='white', zorder=3)
        b.plot(g.rest_fa, g.sens, color=c, ls=ls, lw=lw, zorder=3 if k=='Fuzzy_personalised' else 2)
        b.plot(g.rest_fa.iloc[::10], g.sens.iloc[::10], ls='none', marker=mk, ms=4, color=c, mfc='white', zorder=3)
    a.set_xlim(0,100); a.set_ylim(0,100); a.set_xlabel('Stress windows detected (%)'); a.set_ylabel('Exercise windows labelled as stress (%)')
    a.set_title('(a) Sensitivity vs. exercise misfire (lower is better)')
    b.plot([0,100],[0,100], color='#999999', lw=0.8, ls='-')
    b.axvline(10, color='#999999', lw=0.8, ls='--'); b.text(11, 4, 'rest false alarms = 10%', fontsize=7, color='#555555')
    b.set_xlim(0,100); b.set_ylim(0,100); b.set_xlabel('Rest windows labelled as stress (%)'); b.set_ylabel('Stress windows detected (%)')
    b.set_title('(b) Stress vs. rest (ROC)')
    a.legend(loc='upper left', fontsize=7, ncol=1)
    fig.tight_layout(w_pad=2.5); save(fig, 'Fig5_tradeoff.png')

def fig6(subj='S04'):
    o = pd.read_csv(os.path.join(R,'pred_Fuzzy_personalised.csv'), parse_dates=['t'])
    fig, axes = plt.subplots(4, 2, figsize=(10.5, 6.4), sharex='col', gridspec_kw={'height_ratios':[1,1,1,1.3]})
    for j, sess in enumerate(['STRESS','AEROBIC']):
        d = o[(o.subject==subj) & (o.session==sess)].sort_values('t').reset_index(drop=True)
        x = (d.t - d.t.iloc[0]).dt.total_seconds()/60
        cols = [('eda_slope', 60, 'Rising sweat\n(µS/min)', M_GREEN), ('d_hr', 1, 'HR change\n(bpm)', M_RED), ('motion', 1, 'Movement (g)', M_PURPLE)]
        for i,(c,k,lab,col) in enumerate(cols):
            axes[i,j].plot(x, d[c]*k, '.-', color=col, ms=3, lw=0.9)
            if j==0: axes[i,j].set_ylabel(lab, fontsize=8)
        ax = axes[3,j]
        ax.plot(x, d.stress_level, '-o', color=M_ORANGE, ms=3, lw=1.3, mfc='white', label='Stress level')
        ax.plot(x, d.exercise_intensity, '-s', color=M_BLUE, ms=3, lw=1.3, mfc='white', label='Exercise intensity')
        ax.set_ylim(-3, 103); ax.set_xlabel('Time within labelled stages (min)')
        if j==0: ax.set_ylabel('Fuzzy outputs'); ax.legend(loc='upper left', fontsize=7, ncol=2)
        # shade stages
        for st, g in d.groupby('stage', sort=False):
            xs = x[g.index]; 
            for axx in axes[:,j]:
                if sess=='STRESS' and g.label.iloc[0]=='stress': axx.axvspan(xs.min()-0.25, xs.max()+0.25, color='#f3d6c8', alpha=0.6, lw=0)
            if sess=='STRESS':
                axes[0,j].text((xs.min()+xs.max())/2, 1.02, {'Real Opinion':'Op1','Opposite Opinion':'Op2','Subtract':'Sub'}.get(st, st.replace('First ','').replace('Second ','')), transform=axes[0,j].get_xaxis_transform(), ha='center', fontsize=6.5, rotation=0)
            else:
                axes[0,j].text((xs.min()+xs.max())/2, 1.02, st.replace(' rpm',''), transform=axes[0,j].get_xaxis_transform(), ha='center', fontsize=6.5)
        axes[0,j].set_title(('(a) Stress session' if j==0 else '(b) Aerobic session, cadence in rpm'), pad=14)
    fig.align_ylabels(axes[:,0]); fig.tight_layout(h_pad=0.6, w_pad=2)
    save(fig, 'Fig6_example_participant.png')

if __name__ == '__main__':
    import sys
    for f in sys.argv[1:] or ['fig4','fig5','fig6']: globals()[f](); print('ok', f)
