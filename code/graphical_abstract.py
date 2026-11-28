"""Graphical abstract (MDPI: >= 1100 x 560 px, landscape). Retro palette matching the paper figures."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle, Polygon

INK, TEAL, NAVY, RUST, MUSTARD, OLIVE, PAPER = '#2b2b2b', '#2f6f73', '#24435c', '#b5482a', '#d39b2a', '#6f7d3c', '#fbf7ee'
GRID, MUTED = '#e3dccb', '#6a6253'
plt.rcParams.update({'font.family': 'Liberation Sans', 'text.color': INK})

W, H = 22.0, 11.2                       # figure units == inches; 100 dpi -> 2200 x 1120 px
fig = plt.figure(figsize=(W, H), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
fig.patch.set_facecolor('white')

def card(x, y, w, h, fc=PAPER, ec=INK, lw=1.6):
    ax.add_patch(Rectangle((x+0.12, y-0.12), w, h, fc='#cfc6b2', ec='none', zorder=1))      # print-style shadow
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=2))

def arrow(x0, y0, x1, y1, c=INK, lw=2.6):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=28, color=c, lw=lw, zorder=6))

def trace(x, y, w, h, kind, color, label):
    t = np.linspace(0, 1, 400); rng = np.random.default_rng(3)
    if kind == 'rise':
        s = 0.15 + 0.7/(1+np.exp(-(t-0.45)*14)) + 0.025*rng.standard_normal(400)
    elif kind == 'flat':
        s = 0.5 + 0.04*np.sin(t*9) + 0.02*rng.standard_normal(400)
    else:  # vibration
        s = 0.5 + 0.42*np.sin(t*190)*(0.55+0.45*np.sin(t*7)**2) + 0.05*rng.standard_normal(400)
    ax.plot(x + t*w, y + np.clip(s, 0, 1)*h, color=color, lw=2.2, zorder=4, solid_capstyle='round')
    ax.text(x - 0.15, y + h/2, label, ha='right', va='center', fontsize=15, color=MUTED, zorder=4)

def watch(cx, cy, s=1.0):
    ax.add_patch(FancyBboxPatch((cx-0.33*s, cy-1.0*s), 0.66*s, 2.0*s, boxstyle='round,pad=0.02,rounding_size=0.25', fc='#d8cfbb', ec=INK, lw=1.4, zorder=3))
    ax.add_patch(FancyBboxPatch((cx-0.55*s, cy-0.55*s), 1.1*s, 1.1*s, boxstyle='round,pad=0.02,rounding_size=0.22', fc=NAVY, ec=INK, lw=1.6, zorder=4))
    ax.add_patch(Circle((cx, cy), 0.28*s, fc=MUSTARD, ec='none', zorder=5))

# ---------------- left: two situations, same wrist signals ----------------
ax.text(0.55, 10.75, 'Same arousal, different cause', fontsize=24, weight='bold', color=INK, va='center')
rows = [('Stress task', 'rise', 'flat', 6.7, RUST), ('Cycling', 'rise', 'vib', 2.25, TEAL)]
for name, hr, mv, y0, col in rows:
    card(0.55, y0, 7.1, 3.55)
    ax.text(0.85, y0+3.12, name, fontsize=20, weight='bold', color=col, va='center')
    watch(1.45, y0+1.4, 0.9)
    trace(4.15, y0+2.10, 2.55, 0.72, 'rise', RUST, 'Heart rate')
    trace(4.15, y0+1.20, 2.55, 0.72, 'rise', OLIVE, 'Sweat')
    trace(4.15, y0+0.30, 2.55, 0.72, mv, NAVY, 'Wrist')
    ax.text(6.82, y0+0.66, 'still' if mv == 'flat' else 'vibrating', fontsize=13.5, style='italic', weight='bold', color=NAVY, ha='left', va='center')
    arrow(7.85, y0+1.78, 9.05, 5.75 if name == 'Stress task' else 5.15)

# ---------------- middle: fuzzy rules ----------------
card(9.2, 2.25, 5.0, 6.9, fc='#f6e3c4')
ax.text(11.7, 8.55, 'Fuzzy inference', fontsize=22, weight='bold', ha='center', va='center')
ax.text(11.7, 8.0, '15 readable rules · 12 fitted numbers', fontsize=13.5, color=MUTED, ha='center', va='center')
# membership functions
mx, my, mw, mh = 9.75, 5.75, 3.9, 1.5
xs = np.linspace(0, 1, 300)
low = np.clip((0.5-xs)/0.5, 0, 1); med = np.clip(np.minimum(xs/0.5, (1-xs)/0.5), 0, 1); high = np.clip((xs-0.5)/0.5, 0, 1)
for yv, c, lab, px in [(low, TEAL, 'Low', 0.04), (med, MUSTARD, 'Medium', 0.5), (high, RUST, 'High', 0.96)]:
    ax.plot(mx + xs*mw, my + yv*mh, color=c, lw=2.6, zorder=4)
    ax.text(mx + px*mw, my + mh + 0.22, lab, color=c, fontsize=13, ha='center', va='center', weight='bold')
ax.plot([mx, mx+mw], [my, my], color=INK, lw=1.2, zorder=4)
# rules
ax.text(11.7, 4.75, 'IF heart rate and sweat rise', fontsize=15.5, ha='center', va='center')
ax.text(11.7, 4.25, 'AND wrist is still  →  stress', fontsize=15.5, ha='center', va='center', color=RUST, weight='bold')
ax.plot([9.8, 13.6], [3.75, 3.75], color=GRID, lw=1.5)
ax.text(11.7, 3.25, 'IF wrist vibrates', fontsize=15.5, ha='center', va='center')
ax.text(11.7, 2.75, '→  exercise, not stress', fontsize=15.5, ha='center', va='center', color=TEAL, weight='bold')

# outputs
arrow(14.35, 6.3, 15.35, 7.55); arrow(14.35, 5.1, 15.35, 3.95)

def gauge(cx, cy, r, val, col, title, sub):
    th = np.linspace(np.pi, 0, 200)
    ax.plot(cx + r*np.cos(th), cy + r*np.sin(th), color=GRID, lw=13, solid_capstyle='butt', zorder=3)
    tv = np.linspace(np.pi, np.pi*(1-val/100), 200)
    ax.plot(cx + r*np.cos(tv), cy + r*np.sin(tv), color=col, lw=13, solid_capstyle='butt', zorder=4)
    a = np.pi*(1-val/100)
    ax.plot([cx, cx+0.78*r*np.cos(a)], [cy, cy+0.78*r*np.sin(a)], color=INK, lw=2.2, zorder=5)
    ax.add_patch(Circle((cx, cy), 0.08, fc=INK, zorder=6))
    ax.text(cx, cy-0.38, title, fontsize=15.5, weight='bold', ha='center', va='center')
    ax.text(cx, cy-0.82, sub, fontsize=12.5, color=MUTED, ha='center', va='center')

card(15.5, 6.0, 2.55, 3.15); card(15.5, 2.25, 2.55, 3.15)
gauge(16.78, 7.45, 0.85, 82, RUST, 'Stress', 'level 0–100')
gauge(16.78, 3.70, 0.85, 85, TEAL, 'Exercise', 'intensity 0–100')

# ---------------- right: key result ----------------
card(18.45, 2.25, 3.1, 6.9)
ax.text(20.0, 8.55, 'Exercise read', fontsize=17, weight='bold', ha='center', va='center')
ax.text(20.0, 8.08, 'as stress', fontsize=17, weight='bold', ha='center', va='center')
ax.text(20.0, 7.6, '35 people, unseen in training', fontsize=11.5, color=MUTED, ha='center', va='center')
bars = [('Fuzzy\n(ours)', 13.8, RUST), ('Black-box\nmodels', 27.2, NAVY), ('', 84.0, NAVY)]
bx0, by0, bh = 18.9, 3.0, 4.0                       # bar area: values 0..90 mapped to height bh
def yv(v): return by0 + v/90*bh
# fuzzy bar
ax.add_patch(Rectangle((19.05, by0), 0.95, yv(13.8)-by0, fc=RUST, ec=INK, lw=1.2, zorder=4))
ax.text(19.525, yv(13.8)+0.28, '14%', fontsize=17, weight='bold', ha='center', va='center', color=RUST)
# black-box range bar (best to worst)
ax.add_patch(Rectangle((20.35, by0), 0.95, yv(27.2)-by0, fc=NAVY, ec=INK, lw=1.2, zorder=4))
ax.add_patch(Rectangle((20.35, yv(27.2)), 0.95, yv(84.0)-yv(27.2), fc=NAVY, ec=INK, lw=1.2, alpha=0.35, zorder=4))
ax.text(20.825, yv(84.0)+0.28, '27–84%', fontsize=17, weight='bold', ha='center', va='center', color=NAVY)
ax.plot([18.95, 21.45], [by0, by0], color=INK, lw=1.4, zorder=5)
ax.text(19.525, by0-0.38, 'Fuzzy', fontsize=13.5, ha='center', va='center', weight='bold', color=RUST)
ax.text(20.825, by0-0.38, 'Black box', fontsize=13.5, ha='center', va='center', weight='bold', color=NAVY)

# ---------------- bottom strip ----------------
ax.add_patch(Rectangle((0.55, 0.55), 21.0, 1.05, fc=NAVY, ec='none', zorder=2))
ax.text(11.05, 1.075, 'A small, readable fuzzy module tells mental stress from exercise on the wrist, as a context input for artificial pancreas systems',
        fontsize=17, color='white', ha='center', va='center', zorder=3)

fig.savefig('graphical_abstract.png', dpi=100, facecolor='white')
print('saved', fig.get_size_inches()*100)
