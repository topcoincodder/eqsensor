"""Chronological feature extraction, calibrated station scoring and network review.

Pipeline implemented here:

1. ``build_features``     - one row of features per station per hourly window
2. ``score_stations``     - per-station anomaly score against its own baseline
3. ``network_review``     - flag hours where several stations are anomalous
4. ``evaluate_synthetic`` - compare flags with the known synthetic injection

Python 3.6 note: ``ModelConfig`` is a plain class instead of a frozen
``@dataclass`` (dataclasses only exist from Python 3.7).
"""
from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .signal import extract_features

# Features produced by the signal-processing step.
FEATURES = ['peak_amplitude', 'dominant_frequency_hz', 'peak_psd', 'band_power', 'band_rms']
# Features actually used by the anomaly models.
# Peak amplitude, PSD and band RMS are related, not independent votes.
MODEL_FEATURES = ['dominant_frequency_hz', 'log_band_power', 'log_peak_amplitude']


class ModelConfig(object):
    """Settings of the anomaly scoring and of the network decision."""

    def __init__(self, baseline_hours=72, train_fraction=2 / 3,
                 calibration_quantile=.95, minimum_robust_score=4.0,
                 min_stations=3, correlation_hours=12, seed=42):
        self.baseline_hours = baseline_hours              # hours of known background data
        self.train_fraction = train_fraction              # share of baseline used for fitting
        self.calibration_quantile = calibration_quantile  # quantile that sets the threshold
        self.minimum_robust_score = minimum_robust_score  # threshold is never below this
        self.min_stations = min_stations                  # stations needed for a network flag
        self.correlation_hours = correlation_hours        # length of the rolling correlation
        self.seed = seed                                  # random seed of the Isolation Forest

    def as_dict(self):
        """Settings as an ordered dict (replaces ``dataclasses.asdict``)."""
        return OrderedDict([
            ('baseline_hours', self.baseline_hours),
            ('train_fraction', self.train_fraction),
            ('calibration_quantile', self.calibration_quantile),
            ('minimum_robust_score', self.minimum_robust_score),
            ('min_stations', self.min_stations),
            ('correlation_hours', self.correlation_hours),
            ('seed', self.seed),
        ])


def build_features(rec, config):
    """Cut the recording into hourly windows and extract features from each."""
    # Step 1: validate the data and the signal settings.
    rec.validate()
    config.validate()

    # Step 2: the recording must have the sample rate the settings expect.
    if not np.isclose(rec.fs, config.fs):
        raise ValueError('Recording and signal sample rates differ.')

    # Step 3: count the complete windows. A recording with no complete window
    # or with a partial last window is rejected (nothing is padded or cut).
    n = config.window_samples
    num = rec.values.shape[1] // n
    if num < 1:
        raise ValueError('No complete windows available.')
    if rec.values.shape[1] % n:
        raise ValueError('Partial trailing window. Supply complete windows explicitly.')

    # Step 4: start time of the recording, converted to UTC.
    start = pd.Timestamp(rec.start_utc).tz_convert('UTC')

    rows = []
    for i, station in enumerate(rec.station_ids):
        for k in range(num):
            # Step 5: the timestamp of a window is its END: the result only
            # exists once the full hour has been recorded.
            end = start + pd.Timedelta(seconds=(k + 1) * config.window_seconds)

            # Step 6: cut window k of station i out of the long waveform.
            window = rec.values[i, k * n:(k + 1) * n]

            # Step 7: a perfectly constant window means a dead sensor: stop.
            if np.ptp(window) == 0:
                raise ValueError('Flatline at station {}, window {}; resolve sensor '
                                 'outage before analysis.'.format(station, k))

            # Step 8: spectral features of this window, plus its identity.
            row = OrderedDict([('station', station),
                               ('window_index', k),
                               ('window_end_utc', end.isoformat())])
            row.update(extract_features(window, config))
            rows.append(row)

    # Step 9: one table with a row per (station, window).
    df = pd.DataFrame(rows)

    # Step 10: power and amplitude span orders of magnitude, so the models use
    # their log10. ``np.maximum(..., tiny)`` protects against log10(0).
    for f in ('band_power', 'peak_amplitude'):
        df['log_' + f] = np.log10(np.maximum(df[f], np.finfo(float).tiny))
    return df


def score_stations(features, c):
    """Fit first chronological baseline subset; calibrate on the rest; score held-out only.

    Robust score = max absolute median/MAD standardized feature deviation.
    IsolationForest provides a separate diagnostic score, not a second independent vote.
    """
    # Step 1: check the model settings.
    if (c.baseline_hours < 36 or not .5 <= c.train_fraction <= .8
            or not .5 < c.calibration_quantile < 1):
        raise ValueError('Need >=36 baseline windows and valid train/calibration parameters.')
    if c.minimum_robust_score <= 0 or c.correlation_hours < 3:
        raise ValueError('Invalid score threshold or correlation window.')

    pieces = []            # scored table of each station
    models = OrderedDict()  # calibration summary of each station

    # Step 2: every station is handled separately, against its OWN history.
    for station, g in features.groupby('station', sort=False):
        # Step 3: put the windows in time order.
        g = g.sort_values('window_index').copy()
        if len(g) <= c.baseline_hours:
            raise ValueError('Baseline must end before held-out data begins.')

        # Step 4: split the timeline. ``b`` marks baseline windows. The first
        # ``train_n`` baseline windows are for training, the remaining baseline
        # windows are for calibration, everything later is held-out.
        b = g['window_index'].values < c.baseline_hours
        idx = np.flatnonzero(b)
        train_n = int(len(idx) * c.train_fraction)

        # Step 5: feature matrix, one row per window, one column per feature.
        X = g[MODEL_FEATURES].values.astype(float)
        train, cal = X[:train_n], X[train_n:len(idx)]
        if len(cal) < 8 or not np.all(np.isfinite(X)):
            raise ValueError('Insufficient calibration data or nonfinite features.')

        # Step 6: robust "normal" level and spread from the TRAINING windows
        # only: median, and MAD scaled by 1.4826 so it is comparable to a
        # standard deviation.
        med = np.median(train, axis=0)
        mad = 1.4826 * np.median(np.abs(train - med), axis=0)

        # Step 7: lower limit for the spread, one value per model feature.
        # Avoid a divide-by-zero and overreaction to tiny baseline variation.
        floor = np.array([.0008, .04, .04])
        scale = np.maximum(mad, floor)

        # Step 8: standardize ALL windows with the training median and scale.
        # ``z`` = how many "robust standard deviations" away from normal.
        z = (X - med) / scale

        # Step 9: robust score of a window = its largest absolute deviation
        # over the three features.
        score = np.max(np.abs(z), axis=1)

        # Step 10: threshold = 95th percentile of the CALIBRATION scores, but
        # never below ``minimum_robust_score``.
        threshold = float(max(c.minimum_robust_score,
                              np.quantile(score[train_n:len(idx)], c.calibration_quantile)))

        # Step 11: Isolation Forest fitted on the same training windows gives
        # a second, diagnostic score (higher = more unusual). Its threshold is
        # also taken from the calibration windows.
        iforest = IsolationForest(n_estimators=128, random_state=c.seed,
                                  contamination='auto', n_jobs=1).fit(z[:train_n])
        ifscore = -iforest.score_samples(z)
        ifthreshold = float(np.quantile(ifscore[train_n:len(idx)], c.calibration_quantile))

        # Step 12: label each window with its phase.
        g['phase'] = np.where(g['window_index'].values < train_n, 'train',
                              np.where(b, 'calibration', 'heldout'))

        # Step 13: store standardized features, scores and thresholds.
        for j, f in enumerate(MODEL_FEATURES):
            g['z_' + f] = z[:, j]
        g['robust_score'] = score
        g['robust_threshold'] = threshold
        g['iforest_score'] = ifscore
        g['iforest_threshold'] = ifthreshold

        # Step 14: only HELD-OUT windows (``~b``) can become candidates.
        # Baseline windows never do, whatever their score.
        g['station_candidate'] = (~b) & (score > threshold)
        g['iforest_candidate'] = (~b) & (ifscore > ifthreshold)

        # Step 15: keep what was learned, for the summary file.
        models[station] = OrderedDict([
            ('train_windows', train_n),
            ('calibration_windows', len(cal)),
            ('feature_names', MODEL_FEATURES),
            ('median', med.tolist()),
            ('scale', scale.tolist()),
            ('robust_threshold', threshold),
            ('iforest_threshold', ifthreshold),
        ])
        pieces.append(g)

    # Step 16: join the stations back into one table.
    return pd.concat(pieces, ignore_index=True), models


def network_review(scored, c):
    """Combine the station results of each hour into one network decision."""
    # Step 1: list the stations and check ``min_stations`` is possible.
    stations = list(scored['station'].unique())
    if not 1 <= c.min_stations <= len(stations):
        raise ValueError('min_stations must be between 1 and station count.')

    # Step 2: table of log band power, rows = windows, columns = stations.
    pivot = scored.pivot(index='window_index', columns='station',
                         values='log_band_power').sort_index()

    rows = []
    # Step 3: go through the hourly windows in time order.
    for i, g in scored.groupby('window_index', sort=True):
        # Step 4: every station must have this window.
        if len(g) != len(stations):
            raise ValueError('Station windows not aligned.')

        # Step 5: phase of this window and number of anomalous stations.
        heldout = bool((g['phase'] == 'heldout').all())
        is_train = bool((g['phase'] == 'train').all())
        candidate = g['station_candidate'].values.astype(bool)
        n = int(candidate.sum())

        # Step 6: rolling correlation of log band power between stations.
        # Correlation uses only complete windows up to and including this one.
        hist = pivot.loc[:i].tail(c.correlation_hours)
        corr = hist.corr().values
        # Step 7: keep each station pair once (upper triangle, no diagonal),
        # drop undefined values, then average.
        pairs = corr[np.triu_indices(len(stations), 1)]
        finite = pairs[np.isfinite(pairs)]
        # Step 8: the correlation is only reported once a full 12 h of history
        # exists; before that it is NaN.
        if len(hist) == c.correlation_hours and finite.size:
            mean_corr = float(finite.mean())
        else:
            mean_corr = np.nan

        rows.append(OrderedDict([
            ('window_index', int(i)),
            ('window_end_utc', g['window_end_utc'].iloc[0]),
            ('phase', 'heldout' if heldout else ('train' if is_train else 'calibration')),
            ('candidate_station_count', n),
            ('iforest_station_count', int(g['iforest_candidate'].sum())),
            ('station_ids', ','.join(g['station'].values[candidate])),
            ('median_station_score', float(g['robust_score'].median())),
            ('mean_rolling_log_power_correlation', mean_corr),
            # Step 9: network "research candidate" = held-out hour in which at
            # least ``min_stations`` stations exceed their robust threshold.
            ('network_candidate', bool(heldout and n >= c.min_stations)),
        ]))
    return pd.DataFrame(rows)


def evaluate_synthetic(network, interval):
    """Only compare the held-out windows against a known artificial injection."""
    # Step 1: mark the windows that lie inside the injected interval [a, b).
    a, b = interval
    out = network.copy()
    out['synthetic_injection'] = (out['window_index'] >= a) & (out['window_index'] < b)

    # Step 2: keep held-out windows only. ``y`` = truth, ``p`` = prediction.
    d = out[out['phase'] == 'heldout']
    y = d['synthetic_injection'].values.astype(bool)
    p = d['network_candidate'].values.astype(bool)

    # Step 3: confusion matrix.
    tp = int((y & p).sum())    # injected and flagged
    fp = int((~y & p).sum())   # not injected but flagged
    tn = int((~y & ~p).sum())  # not injected, not flagged
    fn = int((y & ~p).sum())   # injected but missed

    # Step 4: rates. ``None`` when a denominator would be zero.
    return out, OrderedDict([
        ('true_positive', tp),
        ('false_positive', fp),
        ('true_negative', tn),
        ('false_negative', fn),
        ('recall', tp / (tp + fn) if tp + fn else None),
        ('precision', tp / (tp + fp) if tp + fp else None),
        ('false_positive_rate', fp / (fp + tn) if fp + tn else None),
        ('evaluation_scope',
         'synthetic held-out windows only; NOT earthquake prediction performance'),
    ])
