"""Part 4: paper figures in a classic MATLAB style (600 dpi PNG)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
import fis

HERE = os.path.dirname(__file__); R = os.path.join(HERE,'..','results'); F = os.path.join(HERE,'..','figures')
# MATLAB default line colours (subset that passes colour-blind separation checks)
M_BLUE, M_ORANGE, M_PURPLE, M_CYAN, M_RED = '#0072BD', '#D95319', '#7E2F8E', '#4DBEEE', '#A2142F'
CLS = {'rest':M_BLUE, 'stress':M_ORANGE, 'aerobic':M_PURPLE, 'anaerobic':M_CYAN}
MFC = [M_BLUE, M_ORANGE, M_PURPLE]
PARULA = LinearSegmentedColormap.from_list('parula', [
    (0.2422,0.1504,0.6603),(0.2803,0.2782,0.9221),(0.2440,0.4358,0.9988),(0.1540,0.5902,0.9218),
    (0.0297,0.7082,0.8163),(0.1938,0.7758,0.6251),(0.5044,0.7993,0.3480),(0.8634,0.7406,0.1596),
    (0.9892,0.8136,0.1885),(0.9763,0.9831,0.0538)])
plt.rcParams.update({
    'font.family':'Liberation Sans', 'font.size':9, 'axes.titlesize':10, 'axes.titleweight':'bold',
    'axes.linewidth':0.6, 'axes.edgecolor':'#262626', 'axes.labelcolor':'#262626', 'text.color':'#262626',
    'axes.grid':True, 'grid.color':'#d0d0d0', 'grid.linewidth':0.5, 'grid.linestyle':'-',
    'xtick.direction':'in', 'ytick.direction':'in', 'xtick.top':True, 'ytick.right':True,
    'xtick.color':'#262626', 'ytick.color':'#262626', 'xtick.major.size':3, 'ytick.major.size':3,
    'xtick.major.width':0.6, 'ytick.major.width':0.6,
    'legend.frameon':True, 'legend.edgecolor':'#262626', 'legend.fancybox':False, 'legend.framealpha':1,
    'lines.linewidth':1.5, 'figure.facecolor':'white', 'axes.facecolor':'white'})
def save(fig, name, tight=True):
    fig.savefig(os.path.join(F, name), dpi=600, bbox_inches='tight' if tight else None, facecolor='white'); plt.close(fig)

w = pd.read_csv(os.path.join(R,'windows.csv'))
w['sweat_min'] = w.eda_slope*60
model = fis.FuzzyStressExercise().fit(w)

# ---------------- Figure 1: Simulink-style block diagram ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(10, 2.5)); ax.set_xlim(0, 100); ax.set_ylim(-1.5, 25); ax.axis('off')
    def block(x, y, wd, h, title, sub, shade='white'):
        ax.add_patch(Rectangle((x+0.5, y-0.7), wd, h, fc='#9a9a9a', ec='none'))          # drop shadow
        ax.add_patch(Rectangle((x, y), wd, h, fc=shade, ec='black', lw=1))
        ax.text(x+wd/2, y+h*0.72, title, ha='center', va='center', weight='bold', fontsize=9.5)
        ax.text(x+wd/2, y+h*0.32, sub, ha='center', va='center', fontsize=8.2, linespacing=1.3)
    block(1, 7, 15.5, 15, 'Wrist wearable', 'EDA · heart rate\naccelerometer')
    block(21, 7, 15.5, 15, '30-s windows', 'baseline-relative\nfeatures')
    block(41, 7, 15.5, 15, '3 inputs', 'rising sweat\nheart-rate change\nmovement')
    block(61, 7, 15.5, 15, 'Fuzzy inference', 'Mamdani, 13 rules\nLow / Medium / High', '#fff6d5')
    block(82, 15.5, 17, 7.5, 'Stress level', '0–100')
    block(82, 4.5, 17, 7.5, 'Exercise intensity', '0–100')
    for x in (16.5, 36.5, 56.5):
        ax.add_patch(FancyArrowPatch((x, 14.5), (x+4.3, 14.5), arrowstyle='-|>', mutation_scale=10, color='black', lw=1))
    for y in (19.25, 8.25):
        ax.add_patch(FancyArrowPatch((76.5, 14.5), (81.8, y), arrowstyle='-|>', mutation_scale=10, color='black', lw=1))
    ax.text(68.75, 2.6, 'Key idea: HR and sweat up + still → stress\nHR and sweat up + moving → exercise',
            ha='center', va='center', fontsize=7.8, linespacing=1.4)
    ax.text(90.5, 0.6, 'context input for an\nartificial pancreas controller', ha='center', va='center',
            fontsize=7.8, style='italic', linespacing=1.3)
    save(fig, 'Fig1_workflow.png')

# ---------------- Figure 2: membership functions (fuzzy-toolbox style) ----------------
def fig2():
    specs = [('sweat', 60, 'Rising sweat (µS/min)', (-0.25, 0.45), 'sweat_min'),
             ('heart', 1, 'Heart-rate change from baseline (bpm)', (-15, 45), 'd_hr'),
             ('motion', 1, 'Movement (SD of acceleration, g)', (0, 0.16), 'motion')]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for ax, (v, k, lab, lim, col) in zip(axes, specs):
        x = np.linspace(*lim, 800); p = np.array(model.params[v])*k
        for (term, y), c, peak in zip(fis.partition(x, p).items(), MFC, [lim[0]+0.04*(lim[1]-lim[0]), p[1], lim[1]-0.04*(lim[1]-lim[0])]):
            ax.plot(x, y, color=c)
            ax.text(peak, 1.06, term, color=c, ha='left' if term=='Low' else ('right' if term=='High' else 'center'),
                    va='bottom', fontsize=8.5)
        ax.set_xlim(*lim); ax.set_ylim(-0.02, 1.22); ax.set_yticks([0, .5, 1]); ax.set_xlabel(lab)
        ax.set_title(f'input: "{v}"', fontsize=9, weight='normal')
    axes[0].set_ylabel('Degree of membership')
    fig.tight_layout(w_pad=2); save(fig, 'Fig2_membership_functions.png')

# ---------------- Figure 3: gensurf-style decision surfaces ----------------
def fig3():
    hr = np.linspace(-10, 40, 31); mo = np.linspace(0, 0.14, 31); H, M = np.meshgrid(hr, mo)
    sweat = w.loc[w.label=='stress','eda_slope'].median()
    P = model.predict(pd.DataFrame({'eda_slope': sweat, 'd_hr': H.ravel(), 'motion': M.ravel()}))
    fig = plt.figure(figsize=(10.5, 4.3))
    for i,(col, title) in enumerate([('stress_level','Stress level'), ('exercise_intensity','Exercise intensity')]):
        ax = fig.add_axes([0.0 + 0.46*i, 0.07, 0.46, 0.86], projection='3d')
        Z = P[col].values.reshape(H.shape)
        ax.plot_surface(H, M, Z, cmap=PARULA, vmin=0, vmax=100, rstride=1, cstride=1,
                        edgecolor='black', linewidth=0.25, antialiased=True, shade=False)
        ax.set_xlabel('Heart-rate change (bpm)', labelpad=6); ax.set_ylabel('Movement (g)', labelpad=8)
        ax.set_zlabel(title, labelpad=6); ax.set_zlim(0, 100); ax.view_init(elev=28, azim=-37.5)  # MATLAB default view
        ax.set_box_aspect(None, zoom=0.82); ax.set_yticks([0, 0.05, 0.10]); ax.set_xticks([-10, 0, 10, 20, 30, 40])
        ax.set_title(('(a) ' if i==0 else '(b) ') + title, pad=0)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor('white'); a.pane.set_edgecolor('#262626')
            a._axinfo['grid'].update(color='#d0d0d0', linewidth=0.5)
            a._axinfo['tick'].update(inward_factor=0.2, outward_factor=0)
    fig.text(0.5, 0.02, 'Rising sweat fixed at the median of stress windows', ha='center', fontsize=8)
    save(fig, 'Fig3_decision_surfaces.png', tight=False)

# ---------------- Figure 4: results ----------------
def fig4():
    T = pd.read_csv(os.path.join(R,'main_table.csv'), index_col=0)
    order = ['Fuzzy (personalised)','XGBoost (8 features)','XGBoost (3 features)','Random Forest (3 features)',
             'Logistic Regression (3 features)','Fuzzy (no motion input)']
    names = ['Fuzzy system (ours)','XGBoost, 8 features','XGBoost, 3 features','Random Forest','Logistic Regression','Fuzzy, no movement input']
    vals = T.loc[order,'Exercise misfire (%)'].values
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={'width_ratios':[1.15,1]})
    y = np.arange(len(order))[::-1]
    a.barh(y, vals, height=0.6, color=[M_ORANGE]+[M_BLUE]*(len(order)-1), edgecolor='black', linewidth=0.6)
    for yi, v in zip(y, vals): a.text(v+1.5, yi, f'{v:.1f}%', va='center', fontsize=8)
    a.set_yticks(y); a.set_yticklabels(names); a.set_xlim(0, 100); a.set_ylim(-0.6, len(order)-0.4)
    a.set_xlabel('Exercise windows labelled as stress (%)'); a.grid(axis='y', visible=False)
    a.set_title('(a) Exercise mistaken for stress')
    o = pd.read_csv(os.path.join(R,'pred_Fuzzy_personalised.csv'))
    ae = o[(o.session=='AEROBIC') & (o.level!=92)]
    g = ae.groupby(['subject','level']).exercise_intensity.mean().reset_index().groupby('level').exercise_intensity
    med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
    b.errorbar(med.index, med.values, yerr=[med-q1, q3-med], color=M_PURPLE, marker='o', ms=5, mfc='white',
               capsize=3, elinewidth=0.8, label='Aerobic stages')
    def point(xpos, s, c, mk, lab):
        b.errorbar([xpos], [s.median()], yerr=[[s.median()-s.quantile(.25)],[s.quantile(.75)-s.median()]],
                   fmt=mk, color=c, ms=6, mfc='white', capsize=3, elinewidth=0.8, label=lab)
    point(122, o[o.label=='anaerobic'].groupby('subject').exercise_intensity.mean(), M_CYAN, 's', 'Sprints')
    point(48, o[o.label=='rest'].groupby('subject').exercise_intensity.mean(), M_BLUE, '^', 'Seated rest')
    b.set_xticks([48,60,70,80,90,100,110,122]); b.set_xticklabels(['rest','60','70','80','90','100','110','sprint'])
    b.set_xlim(42, 128); b.set_ylim(0, 100)
    b.set_xlabel('Cycling cadence (rpm)'); b.set_ylabel('Exercise intensity output')
    b.set_title('(b) Graded exercise intensity'); b.legend(loc='lower right', fontsize=7.5)
    b.text(0.02, 0.97, 'median ± IQR across subjects', transform=b.transAxes, va='top', fontsize=7.5)
    fig.tight_layout(w_pad=3); save(fig, 'Fig4_results.png')

# ---------------- Figure S1: confusion chart ----------------
def figS1():
    from sklearn.metrics import confusion_matrix
    o = pd.read_csv(os.path.join(R,'pred_Fuzzy_personalised.csv')); L = ['rest','stress','aerobic','anaerobic']
    cm = confusion_matrix(o.label, o.pred, labels=L); cmn = cm/cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4, 3.5)); ax.grid(False)
    ax.imshow(cmn, cmap=PARULA, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{cmn[i,j]*100:.0f}%\n({cm[i,j]})', ha='center', va='center', fontsize=7.5,
                    color='white' if cmn[i,j] < .45 else 'black')
    ax.set_xticks(range(4)); ax.set_xticklabels(L); ax.set_yticks(range(4)); ax.set_yticklabels(L)
    ax.tick_params(top=False, right=False, length=0)
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
    save(fig, 'FigS1_confusion_matrix.png')

if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, figS1): f(); print('ok', f.__name__)
