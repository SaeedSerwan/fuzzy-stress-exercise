"""Revised rule base (v2): exercise intensity requires a cardiac response; personal EDA scaling."""
import fis
RULES_V2 = fis.RULES[:12] + [
    ({'motion':'High', 'heart':'Low'},    'exercise', 'Light'),
    ({'motion':'High', 'heart':'Medium'}, 'exercise', 'High'),
    ({'motion':'High', 'heart':'High'},   'exercise', 'High'),
]
def add_rel_sweat(w, level_col='eda', base_col='eda_b'):
    """Rising sweat relative to the person's resting skin-conductance level (% of resting level per minute)."""
    w = w.copy(); w['sweat_rel'] = 100*60*w['eda_slope']/w[base_col].clip(lower=0.05); return w

RULES_V2B = fis.RULES[:12] + [
    ({'motion':'High', 'heart':'Low'},    'exercise', 'Moderate'),
    ({'motion':'High', 'heart':'Medium'}, 'exercise', 'High'),
    ({'motion':'High', 'heart':'High'},   'exercise', 'High'),
]

# calm only when BOTH heart and sweat are low (R1+R2 merged into one AND rule); everything else as RULES_V2B
RULES_V2C = [({'motion':'Low', 'heart':'Low', 'sweat':'Low'}, 'stress', 'Low')] + RULES_V2B[2:]
