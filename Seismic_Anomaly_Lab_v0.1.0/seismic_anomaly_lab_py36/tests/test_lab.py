"""Unit tests. Run from the project folder with:

    python -m unittest discover -s tests -v
"""
import io
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

# Make ``seismic_lab`` importable when the package is not installed:
# add the project folder (the parent of this ``tests`` folder) to the path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seismic_lab.signal import SignalConfig, dwt_db4, idwt_db4, preprocess, extract_features
from seismic_lab.data import Recording, save_npz, load_npz, load_csv, synthetic
from seismic_lab.analysis import ModelConfig, build_features, score_stations, network_review, evaluate_synthetic


class SignalTest(unittest.TestCase):
    """Tests of the wavelet transform, the filter and the feature extraction."""

    def test_db4_perfect_reconstruction_non_dyadic(self):
        # Step 1: random signal whose length (7200) is NOT a power of two.
        x = np.random.default_rng(1).normal(size=7200)
        # Step 2: decompose into 8 levels.
        a, d, n = dwt_db4(x, 8)
        self.assertEqual(len(d), 8)
        # Step 3: the inverse transform must give the original signal back.
        np.testing.assert_allclose(idwt_db4(a, d, n), x, atol=1e-10)

    def test_constant_removed(self):
        # A constant input (pure offset) must come out as zero.
        c = SignalConfig()
        y = preprocess(np.ones(c.window_samples) * 100, c)
        self.assertLess(float(np.max(np.abs(y))), 1e-8)

    def test_frequency_and_high_frequency_attenuation(self):
        # Step 1: small tone inside the band (0.07 Hz) plus a 4x stronger
        # tone outside the band (0.5 Hz).
        c = SignalConfig()
        t = np.arange(c.window_samples) / c.fs
        x = 2 * np.sin(2 * np.pi * .07 * t) + 8 * np.sin(2 * np.pi * .5 * t)
        y = preprocess(x, c)
        feat = extract_features(x, c)
        # Step 2: the dominant frequency must be the in-band tone.
        self.assertAlmostEqual(feat['dominant_frequency_hz'], .07, places=3)
        # Step 3: after filtering, the 0.5 Hz tone must be below 2 % of the
        # 0.07 Hz tone.
        f = np.fft.rfftfreq(len(y), 1 / c.fs)
        amp = np.abs(np.fft.rfft(y))
        self.assertLess(amp[np.argmin(abs(f - .5))] / amp[np.argmin(abs(f - .07))], .02)
        # Step 4: the PSD at the peak must be positive.
        self.assertGreater(feat['peak_psd'], 0)

    def test_nonfinite_rejected(self):
        # A window containing NaN must be refused.
        c = SignalConfig()
        x = np.zeros(c.window_samples)
        x[5] = np.nan
        with self.assertRaises(ValueError):
            preprocess(x, c)

    def test_invalid_frequency_rejected(self):
        # fs = 0.2 Hz puts Nyquist (0.1 Hz) below the 0.15 Hz filter edge.
        with self.assertRaises(ValueError):
            SignalConfig(fs=.2).validate()


class DataTest(unittest.TestCase):
    """Tests of file loading and of the input contracts."""

    def setUp(self):
        # Fresh temporary folder for each test, deleted again afterwards.
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def write(self, name, text):
        """Write a small text file into the temporary folder, return its path."""
        path = os.path.join(self.tmp, name)
        with io.open(path, 'w', encoding='utf-8') as fh:
            fh.write(text)
        return path

    def test_npz_roundtrip(self):
        # Save a recording and load it again: the content must be unchanged.
        r = Recording(np.arange(20).reshape(2, 10), ['A', 'B'], 2,
                      '2021-01-01T00:00:00Z', 'counts', 'test')
        p = os.path.join(self.tmp, 'data.npz')
        save_npz(r, p)
        got = load_npz(p)
        np.testing.assert_array_equal(got.values, r.values)
        self.assertEqual(got.station_ids, r.station_ids)

    def test_csv_gap_rejected(self):
        # Rows are 1 s apart but fs=2 Hz expects 0.5 s: must be refused.
        p = self.write('x.csv', u'timestamp,A\n2021-01-01T00:00:00Z,1\n2021-01-01T00:00:01Z,2\n')
        with self.assertRaises(ValueError):
            load_csv(p, 2, 'counts')

    def test_csv_uniform_loaded(self):
        # Rows are 0.5 s apart at fs=2 Hz: accepted, layout [stations, samples].
        p = self.write('x.csv', u'timestamp,A,B\n2021-01-01T00:00:00.000Z,1,2\n'
                                u'2021-01-01T00:00:00.500Z,3,4\n')
        np.testing.assert_array_equal(load_csv(p, 2, 'counts').values, [[1, 3], [2, 4]])

    def test_flatline_rejected(self):
        # One hour of zeros = dead sensor: must be refused with a clear message.
        r = Recording(np.zeros((1, 7200)), ['A'], 2, '2021-01-01T00:00:00Z', 'counts', 'test')
        with self.assertRaisesRegex(ValueError, 'Flatline'):
            build_features(r, SignalConfig())

    def test_partial_window_rejected(self):
        # 7201 samples = one window plus one extra sample: must be refused.
        r = Recording(np.zeros((1, 7201)), ['A'], 2, '2021-01-01T00:00:00Z', 'counts', 'test')
        with self.assertRaises(ValueError):
            build_features(r, SignalConfig())


class ModelTest(unittest.TestCase):
    """Tests of the scoring, of the time separation and of the full pipeline."""

    @staticmethod
    def fake_features():
        # Three stations, 60 hourly windows of quiet features, with a clear
        # jump in power and amplitude during windows 45-49.
        rng = np.random.default_rng(5)
        rows = []
        for s in ['A', 'B', 'C']:
            for i in range(60):
                delta = 2.0 if 45 <= i < 50 else 0
                rows.append({'station': s, 'window_index': i, 'window_end_utc': str(i),
                             'dominant_frequency_hz': .07 + rng.normal(0, .0001),
                             'log_band_power': rng.normal(0, .03) + delta,
                             'log_peak_amplitude': rng.normal(0, .02) + delta / 2})
        return pd.DataFrame(rows)

    def test_chronological_calibration_and_no_baseline_alerts(self):
        c = ModelConfig(baseline_hours=36, min_stations=3)
        scored, models = score_stations(self.fake_features(), c)
        # Step 1: 36 baseline hours split 2/3 - 1/3 = 24 training, 12 calibration.
        self.assertEqual(models['A']['train_windows'], 24)
        self.assertEqual(models['A']['calibration_windows'], 12)
        # Step 2: no baseline window may ever be a candidate.
        self.assertFalse(scored.loc[scored.phase != 'heldout', 'station_candidate'].any())
        # Step 3: the jump (windows 45-49) must be flagged by the network.
        n = network_review(scored, c)
        self.assertTrue(n.loc[n.window_index.between(45, 49), 'network_candidate'].all())

    def test_future_changes_do_not_change_past_scores(self):
        c = ModelConfig(baseline_hours=36, min_stations=3)
        # Step 1: score the original data.
        f = self.fake_features()
        a, meta = score_stations(f, c)
        # Step 2: change only the FUTURE (windows >= 54) and score again.
        f.loc[f.window_index >= 54, 'log_band_power'] += 100
        b, meta2 = score_stations(f, c)
        # Step 3: the fitted models and all earlier scores must be identical,
        # which proves that nothing looks ahead in time.
        self.assertEqual(meta, meta2)
        np.testing.assert_allclose(a.loc[a.window_index < 54, 'robust_score'],
                                   b.loc[b.window_index < 54, 'robust_score'])
        # Step 4: the same must hold for the rolling correlation.
        na = network_review(a, c)
        nb = network_review(b, c)
        np.testing.assert_allclose(
            na.loc[na.window_index < 54, 'mean_rolling_log_power_correlation'],
            nb.loc[nb.window_index < 54, 'mean_rolling_log_power_correlation'],
            equal_nan=True)

    def test_synthetic_end_to_end(self):
        # Step 1: short synthetic recording: 36 h baseline + 24 h held-out.
        rec, interval = synthetic(hours=60, baseline_hours=36, seed=42)
        c = ModelConfig(baseline_hours=36, min_stations=3)
        # Step 2: full pipeline.
        s, _ = score_stations(build_features(rec, SignalConfig(fs=rec.fs)), c)
        n = network_review(s, c)
        _, m = evaluate_synthetic(n, interval)
        # Step 3: the injection lasts 14 hours and most of it must be found,
        # with few false alarms.
        self.assertEqual(m['true_positive'] + m['false_negative'], 14)
        self.assertGreaterEqual(m['recall'], .8)
        self.assertLessEqual(m['false_positive_rate'], .2)


if __name__ == '__main__':
    unittest.main()
