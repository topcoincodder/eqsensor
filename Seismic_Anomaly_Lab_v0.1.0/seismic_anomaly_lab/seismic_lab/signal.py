"""Deterministic, hourly DB4/FFT feature extraction (no cross-window lookahead)."""
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfiltfilt, periodogram, windows

# Orthogonal Daubechies wavelet with four vanishing moments (eight taps).
# Circular analysis convention and its transpose form a perfect-reconstruction pair.
DB4 = np.array([-0.010597401785069032, 0.0328830116668852,
                0.030841381835560764, -0.18703481171909309,
                -0.027983769416859854, 0.6308807679298587,
                0.7148465705529154, 0.2303778133088965])
HIGH = (-1.0)**np.arange(8) * DB4[::-1]

@dataclass(frozen=True)
class SignalConfig:
    fs: float = 2.0
    window_seconds: int = 3600
    levels: int = 8
    filter_low: float = .01
    filter_high: float = .15
    feature_low: float = .01
    feature_high: float = .10

    def validate(self):
        if not (0 < self.filter_low <= self.feature_low < self.feature_high <= self.filter_high < self.fs/2):
            raise ValueError('Require nested positive frequency ranges below Nyquist.')
        if self.levels < 1 or self.window_seconds <= 0 or self.fs <= 0:
            raise ValueError('Invalid wavelet levels, sample rate or window duration.')
        n = self.fs * self.window_seconds
        if not np.isclose(n, round(n), rtol=0, atol=1e-8):
            raise ValueError('Window duration must contain an integer sample count.')
        if n < 8 * 2**(self.levels-1):
            raise ValueError('Window is too short for requested DB4 levels.')
        if self.window_seconds*self.feature_low < 3:
            raise ValueError('Window is too short to resolve lower frequency.')

    @property
    def window_samples(self):
        return round(self.fs*self.window_seconds)


def dwt_db4(x, levels):
    """Return approximation, detail arrays from finest to coarsest, original length."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or levels < 1 or len(x) < 8*2**(levels-1):
        raise ValueError('Invalid wavelet input or decomposition depth.')
    p = (-len(x)) % (2**levels)
    a = np.pad(x, (0,p), mode='reflect') if p else x.copy()
    details = []
    for _ in range(levels):
        n = len(a)
        idx = (2*np.arange(n//2)[:,None] + np.arange(8)) % n
        blocks = a[idx]
        details.append(np.sum(blocks * HIGH, axis=1))
        a = np.sum(blocks * DB4, axis=1)
    return a, details, len(x)


def idwt_db4(a, details, n_original):
    a = np.array(a, dtype=float, copy=True)
    for d in reversed(details):
        if len(a) != len(d):
            raise ValueError('Mismatched coefficient shapes.')
        n = len(a)*2
        y = np.zeros(n)
        base = 2*np.arange(len(a))
        for k in range(8):
            y[(base+k) % n] += DB4[k]*a + HIGH[k]*d
        a = y
    return a[:n_original]


def preprocess(x, c):
    """Demean, retain DB4 bands overlapping the target, then explicit bandpass.

    Instrument correction is deliberately outside this function: input must be
    uniformly sampled and already calibrated, or explicitly marked as counts.
    Reflection padding handles non-dyadic window lengths; each window is independent.
    """
    c.validate()
    x = np.asarray(x, dtype=float)
    if x.shape != (c.window_samples,) or not np.all(np.isfinite(x)):
        raise ValueError('Expected one complete finite window.')
    x = x - x.mean()
    a, d, n = dwt_db4(x, c.levels)
    approx_hi = c.fs / 2**(c.levels+1)
    if approx_hi <= c.filter_low:
        a = np.zeros_like(a)
    for j in range(1,c.levels+1):
        lo, hi = c.fs/2**(j+1), c.fs/2**j
        if hi <= c.filter_low or lo >= c.filter_high:
            d[j-1] = np.zeros_like(d[j-1])
    y = idwt_db4(a,d,n)
    sos = butter(4, [c.filter_low,c.filter_high], btype='bandpass', fs=c.fs, output='sos')
    return sosfiltfilt(sos, y)


def extract_features(x, c):
    y = preprocess(x,c)
    win = windows.hann(len(y), sym=False)
    f = np.fft.rfftfreq(len(y), 1/c.fs)
    amp = 2*np.abs(np.fft.rfft(y*win))/win.sum()
    band = (f>=c.feature_low) & (f<=c.feature_high)
    ii = np.flatnonzero(band)
    k = ii[np.argmax(amp[ii])]
    fp, psd = periodogram(y, fs=c.fs, window=win, detrend=False, scaling='density')
    # Same FFT grid: periodogram density is linear (input unit squared / Hz), not dB.
    assert np.array_equal(f,fp) or np.allclose(f,fp)
    power = float(np.sum(psd[band]) * (c.fs/len(y)))
    return {'peak_amplitude': float(amp[k]), 'dominant_frequency_hz': float(f[k]),
            'peak_psd': float(psd[k]), 'band_power': power,
            'band_rms': float(np.sqrt(np.mean(y*y)))}
