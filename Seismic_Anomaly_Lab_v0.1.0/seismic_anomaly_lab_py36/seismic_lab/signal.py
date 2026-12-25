"""Deterministic, hourly DB4/FFT feature extraction (no cross-window lookahead).

This module turns ONE hour of raw waveform into five numbers (features):

    raw window -> demean -> DB4 wavelet band selection -> Butterworth bandpass
               -> Hann-window FFT / periodogram -> features

Python 3.6 note: ``SignalConfig`` is a plain class instead of a frozen
``@dataclass`` (dataclasses only exist from Python 3.7).
"""
from collections import OrderedDict

import numpy as np
from scipy.signal import butter, sosfiltfilt, periodogram, windows

# Low-pass (scaling) filter of the orthogonal Daubechies wavelet with four
# vanishing moments (eight taps).
# Circular analysis convention and its transpose form a perfect-reconstruction pair.
DB4 = np.array([-0.010597401785069032, 0.0328830116668852,
                0.030841381835560764, -0.18703481171909309,
                -0.027983769416859854, 0.6308807679298587,
                0.7148465705529154, 0.2303778133088965])

# Matching high-pass (wavelet) filter: the low-pass filter reversed, with
# alternating signs (the "quadrature mirror" relation).
HIGH = (-1.0) ** np.arange(8) * DB4[::-1]


class SignalConfig(object):
    """Settings of the signal-processing chain."""

    def __init__(self, fs=2.0, window_seconds=3600, levels=8,
                 filter_low=.01, filter_high=.15,
                 feature_low=.01, feature_high=.10):
        self.fs = fs                          # sample rate (Hz)
        self.window_seconds = window_seconds  # length of one analysis window (s)
        self.levels = levels                  # number of wavelet decomposition levels
        self.filter_low = filter_low          # bandpass lower edge (Hz)
        self.filter_high = filter_high        # bandpass upper edge (Hz)
        self.feature_low = feature_low        # lower edge of the peak-search band (Hz)
        self.feature_high = feature_high      # upper edge of the peak-search band (Hz)

    def validate(self):
        """Raise ValueError if the settings cannot produce meaningful results."""
        # Step 1: the feature band must lie inside the filter band, and the
        # filter band must lie below the Nyquist frequency (fs / 2).
        if not (0 < self.filter_low <= self.feature_low
                < self.feature_high <= self.filter_high < self.fs / 2):
            raise ValueError('Require nested positive frequency ranges below Nyquist.')

        # Step 2: basic sanity of the numeric settings.
        if self.levels < 1 or self.window_seconds <= 0 or self.fs <= 0:
            raise ValueError('Invalid wavelet levels, sample rate or window duration.')

        # Step 3: a window must hold a whole number of samples.
        n = self.fs * self.window_seconds
        if not np.isclose(n, round(n), rtol=0, atol=1e-8):
            raise ValueError('Window duration must contain an integer sample count.')

        # Step 4: the window must be long enough for the deepest wavelet level
        # (the 8-tap filter needs at least 8 coefficients at that level).
        if n < 8 * 2 ** (self.levels - 1):
            raise ValueError('Window is too short for requested DB4 levels.')

        # Step 5: the window must contain at least 3 cycles of the lowest
        # frequency of interest, otherwise that frequency cannot be resolved.
        if self.window_seconds * self.feature_low < 3:
            raise ValueError('Window is too short to resolve lower frequency.')

    @property
    def window_samples(self):
        """Number of samples in one window (7200 for 1 hour at 2 Hz)."""
        return int(round(self.fs * self.window_seconds))

    def as_dict(self):
        """Settings as an ordered dict (replaces ``dataclasses.asdict``)."""
        return OrderedDict([
            ('fs', self.fs),
            ('window_seconds', self.window_seconds),
            ('levels', self.levels),
            ('filter_low', self.filter_low),
            ('filter_high', self.filter_high),
            ('feature_low', self.feature_low),
            ('feature_high', self.feature_high),
        ])


def dwt_db4(x, levels):
    """Forward DB4 wavelet transform.

    Return approximation, detail arrays from finest to coarsest, original length.
    """
    # Step 1: check the input is one finite-length 1-D signal that is long
    # enough for the requested number of levels.
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or levels < 1 or len(x) < 8 * 2 ** (levels - 1):
        raise ValueError('Invalid wavelet input or decomposition depth.')

    # Step 2: each level halves the length, so the length must be a multiple
    # of 2**levels. Pad the end by mirroring the signal when it is not.
    p = (-len(x)) % (2 ** levels)
    a = np.pad(x, (0, p), mode='reflect') if p else x.copy()

    details = []
    for _ in range(levels):
        n = len(a)
        # Step 3: build the index of every 8-sample block. Blocks start at
        # every 2nd sample (downsampling by 2) and wrap around the end of the
        # signal (``% n`` = circular boundary).
        idx = (2 * np.arange(n // 2)[:, None] + np.arange(8)) % n
        blocks = a[idx]
        # Step 4: high-pass filter -> detail coefficients of this level
        # (the upper half of the current frequency range).
        details.append(np.sum(blocks * HIGH, axis=1))
        # Step 5: low-pass filter -> approximation (the lower half), which is
        # split again in the next loop iteration.
        a = np.sum(blocks * DB4, axis=1)
    return a, details, len(x)


def idwt_db4(a, details, n_original):
    """Inverse DB4 wavelet transform (exact inverse of ``dwt_db4``)."""
    a = np.array(a, dtype=float, copy=True)
    # Step 1: rebuild from the coarsest level back to the finest one.
    for d in reversed(details):
        if len(a) != len(d):
            raise ValueError('Mismatched coefficient shapes.')
        # Step 2: the rebuilt signal is twice as long as the coefficients.
        n = len(a) * 2
        y = np.zeros(n)
        base = 2 * np.arange(len(a))
        # Step 3: spread each coefficient back over its 8 output samples
        # (transpose of the analysis step, same circular wrap-around).
        for k in range(8):
            y[(base + k) % n] += DB4[k] * a + HIGH[k] * d
        a = y
    # Step 4: cut off the padding that was added in ``dwt_db4``.
    return a[:n_original]


def preprocess(x, c):
    """Demean, retain DB4 bands overlapping the target, then explicit bandpass.

    Instrument correction is deliberately outside this function: input must be
    uniformly sampled and already calibrated, or explicitly marked as counts.
    Reflection padding handles non-dyadic window lengths; each window is independent.
    """
    # Step 1: check the settings and that ``x`` is exactly one complete,
    # finite window.
    c.validate()
    x = np.asarray(x, dtype=float)
    if x.shape != (c.window_samples,) or not np.all(np.isfinite(x)):
        raise ValueError('Expected one complete finite window.')

    # Step 2: remove the mean (constant offset) of the window.
    x = x - x.mean()

    # Step 3: wavelet decomposition into ``levels`` frequency bands.
    a, d, n = dwt_db4(x, c.levels)

    # Step 4: the approximation covers 0 .. fs / 2**(levels+1) Hz. Zero it if
    # that whole range is below the band of interest.
    approx_hi = c.fs / 2 ** (c.levels + 1)
    if approx_hi <= c.filter_low:
        a = np.zeros_like(a)

    # Step 5: detail level j covers fs / 2**(j+1) .. fs / 2**j Hz. Zero every
    # level that does not overlap the band of interest at all.
    for j in range(1, c.levels + 1):
        lo, hi = c.fs / 2 ** (j + 1), c.fs / 2 ** j
        if hi <= c.filter_low or lo >= c.filter_high:
            d[j - 1] = np.zeros_like(d[j - 1])

    # Step 6: rebuild the signal from the bands that were kept.
    y = idwt_db4(a, d, n)

    # Step 7: wavelet bands have coarse (power-of-two) edges, so apply a
    # 4th-order Butterworth bandpass to cut exactly at filter_low/filter_high.
    # ``sosfiltfilt`` runs the filter forward and backward = zero phase shift.
    sos = butter(4, [c.filter_low, c.filter_high], btype='bandpass',
                 fs=c.fs, output='sos')
    return sosfiltfilt(sos, y)


def extract_features(x, c):
    """Return the five spectral features of one raw window as a dict."""
    # Step 1: clean the window (see ``preprocess``).
    y = preprocess(x, c)

    # Step 2: Hann window to reduce spectral leakage of the FFT.
    win = windows.hann(len(y), sym=False)

    # Step 3: frequency of each FFT bin, and the amplitude spectrum.
    # ``2 * |FFT| / sum(window)`` scales a sine wave to its true amplitude.
    f = np.fft.rfftfreq(len(y), 1 / c.fs)
    amp = 2 * np.abs(np.fft.rfft(y * win)) / win.sum()

    # Step 4: find the strongest bin inside the feature band.
    band = (f >= c.feature_low) & (f <= c.feature_high)
    ii = np.flatnonzero(band)
    k = ii[np.argmax(amp[ii])]

    # Step 5: power spectral density with the same Hann window.
    # Same FFT grid: periodogram density is linear (input unit squared / Hz), not dB.
    fp, psd = periodogram(y, fs=c.fs, window=win, detrend=False, scaling='density')
    assert np.array_equal(f, fp) or np.allclose(f, fp)

    # Step 6: band power = sum of the PSD over the band x width of one bin.
    power = float(np.sum(psd[band]) * (c.fs / len(y)))

    # Step 7: return plain Python floats (easy to write to CSV / JSON).
    return OrderedDict([
        ('peak_amplitude', float(amp[k])),          # amplitude of the strongest bin
        ('dominant_frequency_hz', float(f[k])),     # frequency of the strongest bin
        ('peak_psd', float(psd[k])),                # PSD at the strongest bin
        ('band_power', power),                      # total power in the feature band
        ('band_rms', float(np.sqrt(np.mean(y * y)))),  # RMS of the filtered signal
    ])
