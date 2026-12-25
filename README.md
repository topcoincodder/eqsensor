# eqsensor — Seismic Anomaly Lab

A research-only Python toolkit that screens multi-station microtremor (ambient ground vibration) recordings for unusual hours. It turns raw vertical-component waveforms into hourly spectral features, scores each station against its own historical baseline, and flags hours in which several stations deviate at once.

> **This is not an earthquake predictor or an emergency alert system.**
> The output is a list of *research candidates* for a scientist to review. No probability, magnitude, location or time of any earthquake is produced, and no forecasting skill has been validated.

The method is inspired by Wang et al. (2021), *Preliminary study on abnormal characteristics of microtremor before Hebei Tangshan M5.1 earthquake in 2020*, DOI [10.3969/j.issn.2096-7780.2021.12.002](https://doi.org/10.3969/j.issn.2096-7780.2021.12.002). That paper publishes plots only — no raw waveforms, sampling parameters or instrument responses — so this project is an explicit, testable approximation of its approach, not a reproduction of it. No real Tangshan recordings are included.

![Example dashboard from the synthetic benchmark](Seismic_Anomaly_Lab_v0.1.0/seismic_anomaly_lab/example_output/research_dashboard.png)

*Dashboard from the bundled synthetic benchmark (seed 42). The orange band marks the artificial perturbation; the dashed line marks the end of the baseline.*

## Contents

- [Repository layout](#repository-layout)
- [Which variant should I use?](#which-variant-should-i-use)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Command-line reference](#command-line-reference)
- [Preparing real data](#preparing-real-data)
- [How the pipeline works](#how-the-pipeline-works)
- [Output files](#output-files)
- [Synthetic benchmark](#synthetic-benchmark)
- [Using the Python API](#using-the-python-api)
- [Configuration reference](#configuration-reference)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [Scientific limits](#scientific-limits)
- [Reference](#reference)

## Repository layout

```text
eqsensor/
└── Seismic_Anomaly_Lab_v0.1.0/
    ├── seismic_anomaly_lab/          Main implementation (Python 3.10+)
    │   ├── seismic_lab/
    │   │   ├── data.py               Recording container, NPZ/CSV loaders, synthetic generator
    │   │   ├── signal.py             DB4 wavelet transform, bandpass filter, FFT/PSD features
    │   │   ├── analysis.py           Hourly features, station scoring, network review, evaluation
    │   │   └── cli.py                `seismic-lab` command, output files, dashboard plot
    │   ├── tests/test_lab.py         13 unit and end-to-end tests
    │   ├── example_output/           Fully executed demo run (seed 42)
    │   ├── verification.txt          Recorded test run and demo summary
    │   ├── pyproject.toml
    │   └── README.md
    └── seismic_anomaly_lab_py36/     Port of the same code for Python 3.6
        ├── seismic_lab/              Same four modules, commented step by step
        ├── tests/test_lab.py         The same 13 tests
        ├── setup.py
        ├── requirements.txt          Pinned library versions for Python 3.6
        └── README.md
```

Both folders install a package named `seismic_lab` and a command named `seismic-lab`. Install only one of them into a given environment.

## Which variant should I use?

| | `seismic_anomaly_lab` | `seismic_anomaly_lab_py36` |
| --- | --- | --- |
| Python | 3.10 or newer | 3.6 or newer |
| Packaging | `pyproject.toml` | `setup.py` + `requirements.txt` |
| Libraries | numpy ≥ 1.24, scipy ≥ 1.10, pandas ≥ 1.5, scikit-learn ≥ 1.2, matplotlib ≥ 3.6 | numpy ≥ 1.17, scipy ≥ 1.2, pandas ≥ 1.0, scikit-learn ≥ 0.22, matplotlib ≥ 3.0 |
| Code style | Compact, uses dataclasses | Plain classes, every step commented |

Use the main variant unless you are tied to an old interpreter. The method, defaults, command-line options and output files are the same in both. The py36 README lists every language-level difference.

## Installation

Main variant (Python 3.10+):

```bash
cd Seismic_Anomaly_Lab_v0.1.0/seismic_anomaly_lab
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

Python 3.6 port:

```bash
cd Seismic_Anomaly_Lab_v0.1.0/seismic_anomaly_lab_py36
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # newest library versions that still support 3.6
pip install -e .
```

With the dependencies present you can also skip `pip install -e .` and run either variant from inside its folder, using `python -m seismic_lab.cli` in place of `seismic-lab`.

Nothing is downloaded at run time; once the dependencies are installed the tool works offline.

## Quick start

Run the tests, then the seeded synthetic demo:

```bash
python -m unittest discover -s tests -v
seismic-lab demo --out output/demo
```

The demo prints a short summary and writes four files into `output/demo`:

```json
{
  "heldout_windows": 48,
  "network_candidate_windows": 14,
  "synthetic_metrics": {
    "true_positive": 14,
    "false_positive": 0,
    "true_negative": 34,
    "false_negative": 0,
    "recall": 1.0,
    "precision": 1.0,
    "false_positive_rate": 0.0,
    "evaluation_scope": "synthetic held-out windows only; NOT earthquake prediction performance"
  },
  "disclaimer": "Research anomaly scores only. Not a validated earthquake forecast or warning."
}
```

The same run is checked in under `Seismic_Anomaly_Lab_v0.1.0/seismic_anomaly_lab/example_output/` so you can inspect the outputs without running anything.

## Command-line reference

```text
seismic-lab demo    --out DIR [--hours 120] [--seed 42] [--save-recording]
                    [--baseline-hours 72] [--min-stations 3]

seismic-lab analyze --out DIR (--npz FILE | --csv FILE --fs HZ --units TEXT)
                    [--baseline-hours 72] [--min-stations 3]
```

| Option | Applies to | Default | Meaning |
| --- | --- | --- | --- |
| `--out` | both | required | Output folder; created if missing. |
| `--baseline-hours` | both | 72 | Number of leading hourly windows treated as background. Minimum 36. |
| `--min-stations` | both | 3 | Stations that must exceed their threshold in the same hour to flag a network candidate. |
| `--hours` | `demo` | 120 | Length of the synthetic recording. Must be at least `baseline-hours + 24`. |
| `--seed` | `demo` | 42 | Random seed for the synthetic generator. |
| `--save-recording` | `demo` | off | Also write the synthetic waveforms as `synthetic_recording.npz`. |
| `--npz` | `analyze` | — | Input recording in NPZ format (carries its own sample rate and units). |
| `--csv` | `analyze` | — | Input recording as a wide CSV. Requires `--fs` and `--units`. |
| `--fs` | `analyze` | — | CSV sample rate in Hz. |
| `--units` | `analyze` | — | CSV physical units, for example `m/s`, or `counts` for uncorrected data. |

The signal settings (window length, wavelet depth, frequency bands) and the remaining model settings are not exposed on the command line. Change them through the [Python API](#using-the-python-api).

## Preparing real data

The tool expects data that is already clean. It rejects bad input instead of repairing it, so the preparation below happens upstream.

1. **Remove the instrument response.** Convert counts to a physical unit such as ground velocity in m/s, using each station's own response (for MiniSEED, the station's StationXML inventory). ObsPy is a reasonable tool for this; it is not bundled or tested here. If you only have raw counts, pass `counts` as the units and read the results as within-station changes only.
2. **Resample for the band of interest.** The analysis band is 0.01–0.15 Hz and the default sample rate is 2 Hz. Apply an anti-alias low-pass filter before decimating.
3. **Align all stations in UTC** on one shared, strictly uniform sample grid.
4. **Resolve gaps and outages.** There is no interpolation. Any missing or non-finite sample, and any hour in which a station is perfectly flat, stops the run.
5. **Trim to whole hours.** The sample count must be an exact multiple of one window (7200 samples at 2 Hz).

### Wide CSV

One `timestamp` column, then one column per station. Every timestamp must be ISO 8601 with an explicit timezone (`Z` or an offset such as `+00:00`), and spacing must equal `1 / fs` to within a microsecond.

```csv
timestamp,CHD,JTG,LAY,LUX,QIX
2021-01-01T00:00:00.000Z,0.12,0.15,0.08,0.11,0.09
2021-01-01T00:00:00.500Z,0.11,0.14,0.07,0.12,0.10
```

```bash
seismic-lab analyze --csv recording.csv --fs 2 --units "m/s" --baseline-hours 240 --min-stations 3 --out output/real
```

### NPZ

Better for large recordings. All six keys are required.

```python
import numpy as np

np.savez_compressed(
    "recording.npz",
    values=waveforms,                  # float array, shape [stations, samples]
    station_ids=np.array(["CHD", "JTG", "LAY", "LUX", "QIX"]),
    fs=2.0,                            # sample rate in Hz
    start_utc="2021-01-01T00:00:00+00:00",   # must include a timezone
    units="m/s",
    source="response-corrected, anti-alias resampled vertical records; state provenance",
)
```

```bash
seismic-lab analyze --npz recording.npz --baseline-hours 240 --out output/real
```

The command line always builds the analysis for the recording's own sample rate, so an NPZ at another rate works as long as the frequency bands stay below Nyquist.

### Choosing a baseline

The baseline is the leading stretch of the recording. It must be contiguous, representative background, at least 36 hours long, and followed by at least one held-out hour. Thirty-six hours is a software minimum, not a recommendation. A serious study needs months of varied background, chronologically separate calibration and test periods, and event-free periods as well as earthquake periods.

## How the pipeline works

```text
waveforms ──► hourly windows ──► DB4 wavelet + bandpass ──► FFT / PSD features
                                                                   │
network candidates ◄── per-hour station count ◄── per-station robust score
```

### 1. Ingest and validate

Waveforms load into a `Recording` (values, station IDs, sample rate, UTC start, units, source). Validation rejects empty or mis-shaped arrays, duplicate or blank station IDs, non-finite samples, missing units or provenance, and start times without a timezone.

### 2. Window

The recording is cut into complete, non-overlapping 3600-second windows. Each window is processed on its own, so nothing leaks across window edges. A partial trailing window or a flat window raises an error.

### 3. Preprocess each window

1. Subtract the window mean.
2. Decompose with an eight-level orthogonal Daubechies-4 (eight-tap) wavelet. Windows whose length is not a multiple of 2⁸ are reflect-padded, and the filter bank is circular, which gives exact reconstruction.
3. Keep only the detail bands that overlap 0.01–0.15 Hz and zero the rest. At 2 Hz that keeps levels 3 to 7 (about 0.008–0.25 Hz) and discards levels 1, 2 and 8 and the approximation.
4. Reconstruct, then apply a fourth-order zero-phase Butterworth bandpass at 0.01–0.15 Hz to sharpen the band edges. This filter is an implementation choice of this project, not something taken from the paper.

### 4. Extract features

From each preprocessed window, within the 0.01–0.10 Hz feature band:

| Feature | Definition |
| --- | --- |
| `peak_amplitude` | Largest Hann-windowed FFT amplitude, in input units. |
| `dominant_frequency_hz` | Frequency of that peak. Resolution for a one-hour window is about 0.000278 Hz. |
| `peak_psd` | One-sided periodogram density at the peak, in unit²/Hz (linear, not dB). |
| `band_power` | PSD integrated over the feature band, in unit². |
| `band_rms` | RMS of the whole filtered window. |

Each row is stamped with the **end** of its window: a result exists only once that hour is complete.

### 5. Score each station

Peak amplitude, PSD and RMS are mathematically related, so the model uses only three inputs: `dominant_frequency_hz`, `log10(band_power)` and `log10(peak_amplitude)`.

The baseline is split in time order — the first two thirds for training, the last third for calibration.

- **Robust score.** Each feature is standardized with the training median and MAD (scaled by 1.4826). A scale floor (0.0008 Hz for frequency, 0.04 for the two log features) keeps a very quiet baseline from exaggerating small changes. The score is the largest absolute standardized deviation across the three features.
- **Threshold.** The greater of 4.0 and the 95th percentile of the calibration scores.
- **Station candidate.** A held-out window whose score exceeds the threshold. Baseline windows never produce candidates.
- **Isolation Forest.** A 128-tree forest is trained on the same training windows and calibrated the same way. It is reported as a separate diagnostic and never counts as a second vote.

No fit ever uses held-out data, and each station is compared only with its own history; raw amplitudes are not compared across stations.

### 6. Review the network

For each hour the tool counts the stations that are candidates. A held-out hour becomes a **network research candidate** when that count reaches `--min-stations`.

It also reports the mean pairwise correlation of log band power over the trailing 12 hours, using only the current and earlier windows. This is descriptive context. It is not evidence of a common tectonic cause and does not add to the count.

### 7. Export

Scores, thresholds, calibration values and provenance are written to the output folder. No alert is issued.

## Output files

| File | Contents |
| --- | --- |
| `station_features.csv` | One row per station per hour: the five features, the two log features, phase (`train`, `calibration`, `heldout`), standardized values (`z_*`), robust and Isolation Forest scores with their thresholds, and the two candidate flags. |
| `network_candidates.csv` | One row per hour: window end time, phase, number and names of candidate stations, Isolation Forest station count, median station score, rolling correlation, and the `network_candidate` flag. Demo runs add `synthetic_injection`. |
| `summary.json` | Data source, units, stations, sample rate, full signal and model configuration, each station's training median, scale and thresholds, candidate totals, and (demo only) the confusion matrix. |
| `research_dashboard.png` | Six stacked panels over time: peak amplitude, dominant frequency, peak PSD, robust score, candidate station count with network candidates marked, and rolling correlation. |
| `synthetic_recording.npz` | Demo only, with `--save-recording`: the generated waveforms. |

To list the flagged hours:

```python
import pandas as pd

net = pd.read_csv("output/real/network_candidates.csv")
print(net.loc[net.network_candidate, ["window_end_utc", "candidate_station_count", "station_ids"]])
```

## Synthetic benchmark

`seismic-lab demo` checks that the code responds to a change that was put there on purpose, and that baseline and held-out data stay separate.

- Five artificial stations (CHD, JTG, LAY, LUX, QIX), 120 hours at 2 Hz.
- Hours 0–72 are baseline (48 training, 24 calibration); hours 72–120 are held out.
- Each station carries a tone between 0.020 and 0.071 Hz, shared daily and 8-hour amplitude variation, a station-specific slow modulation, an in-band 0.095 Hz component, an out-of-band 0.37 Hz component and random noise.
- During hours 78–92 (14 windows) four stations have their carrier amplitude multiplied by 3.6, and LUX has its frequency shifted from 0.020 to 0.014 Hz.

With seed 42 all 14 perturbed hours are flagged and none of the other 34 held-out hours are. This measures only whether the software detects a large, clean, known perturbation. It says nothing about earthquakes and must not be quoted as prediction accuracy.

## Using the Python API

The command line is a thin wrapper around four functions:

```python
from seismic_lab.data import load_npz
from seismic_lab.signal import SignalConfig
from seismic_lab.analysis import ModelConfig, build_features, score_stations, network_review

rec = load_npz("recording.npz")

signal_cfg = SignalConfig(fs=rec.fs)
model_cfg = ModelConfig(baseline_hours=240, min_stations=3, calibration_quantile=0.99)

features = build_features(rec, signal_cfg)             # one row per station per hour
stations, calibration = score_stations(features, model_cfg)
network = network_review(stations, model_cfg)

print(network[network.network_candidate])
```

Other entry points: `load_csv(path, fs, units)`, `save_npz(recording, path)`, `synthetic(hours, fs, seed, baseline_hours)`, `evaluate_synthetic(network, interval)`, and the lower-level `dwt_db4`, `idwt_db4`, `preprocess` and `extract_features` in `seismic_lab.signal`.

## Configuration reference

`SignalConfig`

| Field | Default | Meaning |
| --- | --- | --- |
| `fs` | 2.0 | Sample rate in Hz. Must match the recording. |
| `window_seconds` | 3600 | Window length. Must hold a whole number of samples. |
| `levels` | 8 | Wavelet decomposition depth. |
| `filter_low`, `filter_high` | 0.01, 0.15 | Preprocessing passband in Hz. |
| `feature_low`, `feature_high` | 0.01, 0.10 | Band searched for the peak and integrated for power. Must sit inside the passband. |

`ModelConfig`

| Field | Default | Meaning |
| --- | --- | --- |
| `baseline_hours` | 72 | Leading windows used as background (minimum 36). |
| `train_fraction` | 2/3 | Share of the baseline used for training; the rest calibrates. Allowed range 0.5–0.8. |
| `calibration_quantile` | 0.95 | Quantile of calibration scores used for thresholds. |
| `minimum_robust_score` | 4.0 | Lower bound on the robust threshold. |
| `min_stations` | 3 | Simultaneous station candidates needed for a network candidate. |
| `correlation_hours` | 12 | Trailing window for the rolling correlation (minimum 3). |
| `seed` | 42 | Isolation Forest random seed. |

## Tests

```bash
python -m unittest discover -s tests -v
```

Thirteen tests cover:

- **Signal** — exact DB4 reconstruction on a non-power-of-two length, removal of a constant offset, recovery of a 0.07 Hz tone with a strong 0.5 Hz tone suppressed, rejection of non-finite samples and of a sample rate too low for the band.
- **Data** — NPZ round trip, loading a uniform CSV, rejection of a CSV with a gap, of a flat window and of a partial trailing window.
- **Model** — the 24/12 train/calibration split of a 36-hour baseline, no candidates inside the baseline, past scores and correlations unchanged when future data is altered, and the synthetic benchmark end to end.

Both variants pass all 13 tests on Python 3.12. `verification.txt` in the main variant records an earlier passing run together with the demo summary.

## Troubleshooting

| Message | Cause and fix |
| --- | --- |
| `--csv requires --fs and --units` | CSV files do not carry these; pass both. |
| `Every CSV timestamp must carry an explicit timezone.` | Add `Z` or an offset to every timestamp. |
| `CSV is not strictly uniform; check gaps, duplicates and sample rate.` | Timestamps are not exactly `1 / fs` apart. Fix gaps or duplicates, or correct `--fs`. |
| `Missing/nonfinite samples are rejected; do not silently interpolate gaps.` | The data contains NaN or infinite values. Resolve the gaps upstream. |
| `Partial trailing window. Supply complete windows explicitly.` | Trim the recording to a whole number of hours. |
| `Flatline at station X, window N; resolve sensor outage before analysis.` | A station is constant for a full hour. Drop the station or the affected period. |
| `Baseline must end before held-out data begins.` | The recording is not longer than `--baseline-hours`. |
| `Need >=36 baseline windows and valid train/calibration parameters.` | Raise `--baseline-hours` to at least 36. |
| `min_stations must be between 1 and station count.` | `--min-stations` exceeds the number of stations in the file. |
| `Require nested positive frequency ranges below Nyquist.` | The sample rate is too low for the 0.15 Hz passband (it must be above 0.3 Hz). |
| `Need >=36 baseline hours and >=24 held-out hours.` | In `demo`, raise `--hours` or lower `--baseline-hours`. |

## Scientific limits

- The source paper is a retrospective case study of one event, not a validated operational method. Its data, normalization and exact filter settings are unavailable and may differ from what is implemented here.
- Results are hourly and after the fact. Zero-phase filtering needs the whole window, so this is not sample-level real-time processing.
- Weather, ocean noise, traffic and instrument maintenance can move several stations together. Simultaneous anomalies and high correlation are not evidence of a tectonic source. This version has no environmental correction; such covariates must be joined by timestamp and assessed separately.
- FFT amplitude, PSD and RMS are related quantities and must not be counted as independent confirmation. The same applies to the Isolation Forest score.
- Neither scoring method can infer magnitude, location or timing.
- No LSTM, Transformer or earthquake-label-trained model is included. Those would first need an audited real dataset, a clear held-out evaluation protocol and a comparison against simple baselines.
- A proper evaluation would report candidates per station per day, event-based sensitivity, lead-time distribution, reproducibility across independent events and environmentally driven false positives.

An isolated anomalous window does not mean an earthquake is coming.

## Reference

Wang et al. (2021). *Preliminary study on abnormal characteristics of microtremor before Hebei Tangshan M5.1 earthquake in 2020.* DOI [10.3969/j.issn.2096-7780.2021.12.002](https://doi.org/10.3969/j.issn.2096-7780.2021.12.002).

No license file is included in this repository.
