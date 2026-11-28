"""Shared helpers for external validation: ECG heart rate, window features, frozen models."""
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, decimate

def ecg_hr(x, fs):
    """Heart rate per sample-time of detected beats (simple Pan-Tompkins-style detector)."""
    b, a = butter(3, [5/(fs/2), 18/(fs/2)], 'band'); y = filtfilt(b, a, x)
    e = np.convolve(np.diff(y, prepend=y[0])**2, np.ones(int(0.12*fs))/int(0.12*fs), 'same')
    thr = pd.Series(e).rolling(int(4*fs), min_periods=1, center=True).quantile(0.98).values*0.25
    pk, _ = find_peaks(e, distance=int(0.27*fs)); pk = pk[e[pk] > thr[pk]]
    return pk/fs

def hr_window(beats, t0, t1):
    b = beats[(beats>=t0)&(beats<t1)]; rr = np.diff(b); rr = rr[(rr>0.27)&(rr<1.6)]
    if len(rr) < 5: return np.nan
    return 60/np.median(rr)

def vib(acc_g, fs):
    """Same vibration feature as the main study: log10 power of |acc| above 3.5 Hz (30-s window, 32 Hz)."""
    mag = np.linalg.norm(acc_g, axis=1); x = mag - mag.mean()
    F = np.abs(np.fft.rfft(x))**2; f = np.fft.rfftfreq(len(x), 1/fs)
    return np.log10(F[f>3.5].sum()/len(x)+1e-9)

def swing(acc_g):
    return np.std(np.linalg.norm(acc_g, axis=1))

def slope(x, fs):
    return np.polyfit(np.arange(len(x))/fs, x, 1)[0] if len(x) > 4 else np.nan
