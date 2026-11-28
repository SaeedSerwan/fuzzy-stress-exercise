"""Part 4: paper figures (600 dpi PNG)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import fis

HERE = os.path.dirname(__file__); R = os.path.join(HERE,'..','results'); F = os.path.join(HERE,'..','figures')
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
CLS = {'rest':'#2a78d6', 'stress':'#eb6834', 'aerobic':'#1baf7a', 'anaerobic':'#eda100'}
SEQ = ['#a9c9f0', '#5b9be3', '#1f5ea8']          # one-hue light->dark for Low/Medium/High
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'axes.edgecolor':INK2, 'axes.labelcolor':INK,
                     'xtick.color':INK2, 'ytick.color':INK2, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.titlesize':10, 'axes.titleweight':'bold', 'legend.frameon':False})
def save(fig, name):
    fig.savefig(os.path.join(F, name), dpi=600, bbox_inches='tight', facecolor='white'); plt.close(fig)

w = pd.read_csv(os.path.join(R,'windows.csv'))
w['sweat_min'] = w.eda_slope*60                      # uS/min for readability
model = fis.FuzzyStressExercise().fit(w)

# ---------------- Figure 1: workflow ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(10, 2.5)); ax.set_xlim(0, 100); ax.set_ylim(-1.5, 25); ax.axis('off')
    boxes = [
        (1,  'Wrist wearable', 'EDA · heart rate\naccelerometer', '#eef4fc'),
        (21, '30-s windows', 'baseline-relative\nfeatures', '#eef4fc'),
        (41, '3 inputs', 'rising sweat\nheart-rate change\nmovement', '#eef4fc'),
        (61, 'Fuzzy inference', 'Low / Medium / High\n13 IF–THEN rules', '#fdf0ea'),
    ]
    for x, t, s, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 7), 16, 16, boxstyle='round,pad=0.4,rounding_size=1.5', fc=c, ec=INK2, lw=0.8))
        ax.text(x+8, 19.5, t, ha='center', va='center', weight='bold', color=INK, fontsize=9.5)
        ax.text(x+8, 12.5, s, ha='center', va='center', color=INK2, fontsize=8.2, linespacing=1.35)
    for y0, t, c in [(16, 'Stress level', '#fdf0ea'), (5.5, 'Exercise intensity', '#e9f7f1')]:
        ax.add_patch(FancyBboxPatch((82, y0), 17, 8, boxstyle='round,pad=0.4,rounding_size=1.5', fc=c, ec=INK2, lw=0.8))
        ax.text(90.5, y0+5.2, t, ha='center', va='center', weight='bold', color=INK, fontsize=9)
        ax.text(90.5, y0+2.4, '0–100', ha='center', va='center', color=INK2, fontsize=8.2)
    for x in (17.8, 37.8, 57.8):
        ax.add_patch(FancyArrowPatch((x, 15), (x+2.6, 15), arrowstyle='-|>', mutation_scale=11, color=INK2, lw=1))
    for y in (20, 9.5):
        ax.add_patch(FancyArrowPatch((77.8, 15), (81.3, y), arrowstyle='-|>', mutation_scale=11, color=INK2, lw=1))
    ax.text(69, 2.2, 'Key idea: arousal while still → stress\narousal while moving → exercise', ha='center', va='center',
            color=INK2, fontsize=7.6, linespacing=1.4)
    ax.text(90.5, 0.6, 'context input for an\nartificial pancreas controller', ha='center', va='center', color=INK2,
            fontsize=7.6, style='italic', linespacing=1.3)
    save(fig, 'Fig1_workflow.png')

# ---------------- Figure 2: membership functions ----------------
def fig2():
    specs = [('sweat', 'sweat_min', 60, 'Rising sweat (µS/min)', (-0.25, 0.45)),
             ('heart', 'd_hr', 1, 'Heart-rate change from baseline (bpm)', (-15, 45)),
             ('motion', 'motion', 1, 'Movement (SD of acceleration, g)', (0, 0.16))]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    for ax, (v, col, k, lab, lim) in zip(axes, specs):
        x = np.linspace(*lim, 600); p = np.array(model.params[v])*k
        mf = fis.partition(x, p)
        for (term, y), c in zip(mf.items(), SEQ):
            ax.plot(x, y, color=c, lw=2, label=term)
        # light distribution strips of rest/stress/exercise windows under the curves
        for i,(lbl, grp) in enumerate([('rest',['rest']),('stress',['stress']),('exercise',['aerobic','anaerobic'])]):
            vals = w.loc[w.label.isin(grp), col].clip(*lim)
            q1, q3 = vals.quantile([.25,.75]); med = vals.median()
            yy = -0.12 - 0.09*i; c = CLS['aerobic'] if lbl=='exercise' else CLS[lbl]
            ax.plot([q1,q3],[yy,yy], color=c, lw=3, solid_capstyle='round'); ax.plot(med, yy, 'o', ms=4.5, color='white', mec=c, mew=1.5)
            if ax is axes[0]: ax.text(lim[0], yy, lbl+' ', ha='right', va='center', fontsize=7.5, color=INK2)
        ax.set_xlim(*lim); ax.set_ylim(-0.4, 1.08); ax.set_yticks([0, .5, 1]); ax.set_xlabel(lab)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    axes[0].set_ylabel('Membership degree')
    axes[1].legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.2), handlelength=1.6)
    fig.text(0.5, -0.1, 'Bars under each axis: interquartile range and median of rest, stress and exercise windows',
             ha='center', fontsize=7.5, color=INK2)
    save(fig, 'Fig2_membership_functions.png')

# ---------------- Figure 3: 3D decision surfaces ----------------
def fig3():
    hr = np.linspace(-10, 40, 60); mo = np.linspace(0, 0.14, 60); H, M = np.meshgrid(hr, mo)
    sweat = w.loc[w.label=='stress','eda_slope'].median()
    grid = pd.DataFrame({'eda_slope': sweat, 'd_hr': H.ravel(), 'motion': M.ravel()})
    P = model.predict(grid)
    fig = plt.figure(figsize=(10.5, 4.4)); fig.subplots_adjust(left=0.0, right=0.94, wspace=0.12)
    for i,(col, title, cmap) in enumerate([('stress_level','Stress level','Oranges'),
                                            ('exercise_intensity','Exercise intensity','Greens')]):
        ax = fig.add_subplot(1, 2, i+1, projection='3d')
        Z = P[col].values.reshape(H.shape)
        ax.plot_surface(H, M, Z, cmap=cmap, vmin=-20, vmax=100, rstride=1, cstride=1, lw=0.1, edgecolor='white', alpha=0.95)
        ax.set_xlabel('Heart-rate change (bpm)', labelpad=6); ax.set_ylabel('Movement (g)', labelpad=8)
        ax.set_zlabel(title, labelpad=6); ax.set_zlim(0, 100); ax.view_init(elev=26, azim=-55); ax.set_box_aspect(None, zoom=0.8)
        ax.set_title(('a) ' if i==0 else 'b) ') + title, pad=0)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis): a.pane.set_facecolor('white'); a.pane.set_edgecolor(GRID)
    fig.text(0.5, 0.01, 'Rising sweat fixed at the median of stress windows', ha='center', fontsize=7.5, color=INK2)
    save(fig, 'Fig3_decision_surfaces.png')

# ---------------- Figure 4: results ----------------
def fig4():
    T = pd.read_csv(os.path.join(R,'main_table.csv'), index_col=0)
    order = ['Fuzzy (personalised)','XGBoost (8 features)','XGBoost (3 features)','Random Forest (3 features)',
             'Logistic Regression (3 features)','Fuzzy (no motion input)']
    names = ['Fuzzy system (ours)','XGBoost, 8 features','XGBoost, 3 features','Random Forest','Logistic Regression','Fuzzy, no movement input']
    vals = T.loc[order,'Exercise misfire (%)'].values
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={'width_ratios':[1.15,1]})
    y = np.arange(len(order))[::-1]
    cols = [CLS['stress'] if i==0 else '#b9b8b2' for i in range(len(order))]
    a.barh(y, vals, height=0.62, color=cols)
    for yi, v in zip(y, vals): a.text(v+1.5, yi, f'{v:.0f}%', va='center', fontsize=8, color=INK)
    a.set_yticks(y); a.set_yticklabels(names); a.set_xlim(0, 100); a.set_xlabel('Exercise windows labelled as stress (%)')
    a.xaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True); a.spines['left'].set_visible(False); a.tick_params(axis='y', length=0)
    a.set_title('a) Exercise mistaken for stress', loc='left')
    o = pd.read_csv(os.path.join(R,'pred_Fuzzy_personalised.csv'))
    ae = o[o.session=='AEROBIC']; ae = ae[ae.level!=92]
    g = ae.groupby(['subject','level']).exercise_intensity.mean().reset_index().groupby('level').exercise_intensity
    med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
    b.fill_between(med.index, q1, q3, color=CLS['aerobic'], alpha=0.18, lw=0)
    b.plot(med.index, med.values, color=CLS['aerobic'], lw=2, marker='o', ms=5, mec='white', mew=1, label='Aerobic stages (median, IQR)')
    sp = o[o.label=='anaerobic'].groupby('subject').exercise_intensity.mean()
    b.errorbar([122], [sp.median()], yerr=[[sp.median()-sp.quantile(.25)],[sp.quantile(.75)-sp.median()]],
               fmt='D', color=CLS['anaerobic'], ms=6, mec='white', capsize=0, lw=2, label='Sprints (median, IQR)')
    rs = o[o.label=='rest'].groupby('subject').exercise_intensity.mean()
    b.errorbar([48], [rs.median()], yerr=[[rs.median()-rs.quantile(.25)],[rs.quantile(.75)-rs.median()]],
               fmt='s', color=CLS['rest'], ms=6, mec='white', capsize=0, lw=2, label='Seated rest')
    b.set_xticks([48,60,70,80,90,100,110,122]); b.set_xticklabels(['rest','60','70','80','90','100','110','sprint'])
    b.set_xlabel('Cycling cadence (rpm)'); b.set_ylabel('Exercise intensity output'); b.set_ylim(0, 100)
    b.yaxis.grid(True, color=GRID, lw=0.6); b.set_axisbelow(True)
    b.set_title('b) Graded exercise intensity', loc='left'); b.legend(loc='lower right', fontsize=7.5)
    fig.tight_layout(w_pad=3); save(fig, 'Fig4_results.png')

# ---------------- Figure S1: confusion matrix ----------------
def figS1():
    from sklearn.metrics import confusion_matrix
    o = pd.read_csv(os.path.join(R,'pred_Fuzzy_personalised.csv')); L = ['rest','stress','aerobic','anaerobic']
    cm = confusion_matrix(o.label, o.pred, labels=L); cmn = cm/cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): ax.text(j, i, f'{cmn[i,j]*100:.0f}%\n({cm[i,j]})', ha='center', va='center', fontsize=7.5,
                                   color='white' if cmn[i,j] > .55 else INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(L); ax.set_yticks(range(4)); ax.set_yticklabels(L)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.spines[:].set_visible(False)
    save(fig, 'FigS1_confusion_matrix.png')

for f in (fig1, fig2, fig3, fig4, figS1): f(); print('ok', f.__name__)
