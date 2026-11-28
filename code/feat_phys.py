"""Physiology features: phasic skin-conductance responses (SCRs) and heart-rate trend."""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

def scr_features(eda, fs, base_level, min_rel=0.5):
    """Count and summed amplitude of SCRs in a window. An SCR is a rise (trough->peak) of the low-passed EDA
    larger than min_rel % of the person's resting skin-conductance level (device-independent threshold)."""
    if len(eda) < fs*10 or not np.isfinite(base_level): return np.nan, np.nan
    b, a = butter(2, min(1.0, 0.45*fs)/(fs/2), 'low'); x = filtfilt(b, a, eda) if len(eda) > 15 else eda
    thr = max(min_rel/100*max(base_level, 0.05), 1e-4)
    pk, _ = find_peaks(x, prominence=thr, distance=int(1.0*fs))
    amps = []
    for p in pk:
        lo = max(0, p-int(4*fs)); t = lo + np.argmin(x[lo:p+1]); amps.append(x[p]-x[t])
    amps = [a_ for a_ in amps if a_ >= thr]
    return len(amps), 100*np.sum(amps)/max(base_level, 0.05)

def hr_trend(t, hr):
    """Slope of heart rate within the window, bpm per minute."""
    ok = np.isfinite(hr)
    if ok.sum() < 5: return np.nan
    return 60*np.polyfit(t[ok], hr[ok], 1)[0]
