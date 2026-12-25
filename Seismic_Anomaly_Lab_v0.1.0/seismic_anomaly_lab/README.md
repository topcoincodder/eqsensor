# Seismic Anomaly Lab v0.1.0

An executable, research-only Python prototype inspired by Wang et al. (2021), *Preliminary study on abnormal characteristics of microtremor before Hebei Tangshan M5.1 earthquake in 2020*, DOI: [10.3969/j.issn.2096-7780.2021.12.002](https://doi.org/10.3969/j.issn.2096-7780.2021.12.002).

**This is not an earthquake predictor or emergency alert system.** The input paper provides plotted results, not raw waveforms, sampling parameters, instrument-response files or enough implementation detail to reproduce the original experiment. This project implements an explicit, independently testable approximation of the methods and extends them with chronological anomaly screening. There is no claim of validated seismic forecasting skill.

## Quick start

Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
python -m unittest discover -s tests -v
seismic-lab demo --out output/demo
```

This produces `station_features.csv`, `network_candidates.csv`, `summary.json` and `research_dashboard.png`. The included `example_output/` is a fully executed example using seed 42. Add `--save-recording` to export the artificial raw signal as NPZ. There are no downloads or online services required after dependencies have been installed.

## Pipeline

1. Ingest aligned vertical-component waveforms (NPZ or wide CSV). Reject gaps, non-finite data, flatlined windows, mismatched sample rates and partial windows rather than implicitly filling them.
2. Split into complete 3600-second windows. Demean each window.
3. Eight-level orthogonal DB4 wavelet decomposition with reflective length padding and circular filter bank. Retain dyadic bands overlapping 0.01–0.15 Hz and reconstruct. Apply a fourth-order zero-phase Butterworth filter within the completed window to define the analysis band more precisely. This filter is an implementation choice, not a claim about the original paper.
4. Calculate Hann-window FFT amplitude and one-sided linear periodogram PSD. Find the strongest amplitude bin within 0.01–0.10 Hz, its matching PSD, and integrated band power. Report RMS on the filtered signal. Frequency resolution for one hour is about 0.000278 Hz.
5. Split chronological baseline into 2/3 model training, 1/3 calibration. Per station, robustly standardize dominant frequency, log band power, and log peak amplitude using training median/MAD. A lower scale floor avoids near-zero baseline variance. Robust score is the largest absolute standardized deviation; the threshold is max(4, calibration 95th percentile). Isolation Forest trained on the same initial baseline provides a separate diagnostic score calibrated on the subsequent baseline. It is not counted as independent confirmation. Trailing baseline windows do not generate candidates.
6. Flag a network **research candidate** only when at least three stations exceed their robust thresholds in the same held-out hour. Compute the mean pairwise trailing 12-hour correlation of log band power using only current and earlier windows; correlation is descriptive, not a causal earthquake indicator or extra vote.
7. Export scores, thresholds, models' calibration summaries, and provenance. No public alert or probability of earthquake is issued.

The feature timestamp is the **window end**; an hourly result is available only after that full hour. This is not sample-level realtime processing. No fit uses test observations. Each station is standardized against its own historical baseline; cross-station raw counts are not treated as calibrated comparable physical amplitudes.

### Input formats for real observations

The expected sample rate should be appropriate for the band of interest (e.g. **2 Hz after anti-alias low-pass resampling**). Before ingestion, use the actual sensor response to convert instrument counts to a known physical unit (e.g. ground velocity m/s), synchronize stations in UTC, resolve gaps, and verify channel orientation. For MiniSEED, perform response removal using the station-specific StationXML inventory and a suitable seismological processing workflow, then export aligned data to NPZ. ObsPy can be used upstream; it is not included or tested here. If only raw counts are available, declare `counts`: this limits interpretation to within-station changes.

Wide CSV example (use all samples, not only the two illustrative rows):

```csv
timestamp,CHD,JTG,LAY,LUX,QIX
2021-01-01T00:00:00.000Z,0.12,0.15,0.08,0.11,0.09
2021-01-01T00:00:00.500Z,0.11,0.14,0.07,0.12,0.10
```

```bash
seismic-lab analyze --csv recording.csv --fs 2 --units 'm/s' --baseline-hours 240 --min-stations 3 --out output/real
```

NPZ for large aligned datasets:

```python
import numpy as np
np.savez_compressed('recording.npz',
    values=waveforms,  # float array [number_of_stations, number_of_samples]
    station_ids=np.array(['CHD','JTG','LAY','LUX','QIX']),
    fs=2.0,
    start_utc='2021-01-01T00:00:00+00:00',
    units='m/s',
    source='response-corrected and anti-alias resampled vertical records; specify provenance')
```

```bash
seismic-lab analyze --npz recording.npz --baseline-hours 240 --out output/real
```

A baseline must be contiguous, known representative background data, with >=36 hours and at least one held-out hour. In a serious study use months of varied background observations, separated chronological calibration and test periods, and event-free as well as earthquake windows. A 36-hour baseline is merely the software minimum, not a scientific recommendation.

## Synthetic benchmark

Five artificial stations, 120 hours sampled at 2 Hz, first 72 hours for baseline (48 training / 24 calibration); 48 held-out hours. During hours 78–92 the generator deliberately increases amplitude at four stations and shifts the dominant frequency of the fifth. The generator also includes shared daily variation, high-frequency components and random measurement noise. This intentionally simple perturbation tests whether code responds to known changes and whether baseline data separation is respected. The included test result must **never** be interpreted as a real earthquake prediction accuracy measurement. No real Tangshan recordings are included.

## Outputs and interpretation

- `station_features.csv`: physical-unit FFT amplitude, dominant frequency (Hz), one-sided peak PSD (unit²/Hz, not dB/Hz), band power (unit²), filtered RMS, standardized features, robust and Isolation Forest scores, thresholds, phase and candidate flags.
- `network_candidates.csv`: completed window timestamp, number and names of candidate stations, median station score, correlation, network candidate. Synthetic runs also include known injection windows.
- `summary.json`: configuration, data source, units, station baseline scale and thresholds, held-out candidate totals, synthetic-only confusion matrix and caveat.
- `research_dashboard.png`: amplitude, frequency, PSD, robust score, network candidates and rolling correlation. Orange background in demo indicates known artificial injection. Dashed vertical line indicates the baseline boundary.

## Scientific limits and next steps

- The original paper is a retrospective case study, not a validated operational predictor. The data are unavailable to this prototype; measurement normalization and precise filter settings may differ.
- Zero-phase preprocessing is valid only after the current hourly window is complete, not for online sample-level alerting.
- A common weather or ocean-noise source can affect multiple stations simultaneously. Correlation is not evidence of common tectonic origin. Environmental covariates (wind, ocean state, precipitation, instrument maintenance, traffic) must be joined by timestamp and used to assess confounding independently; this version has no trained environmental correction model.
- PSD and FFT amplitude are mathematically related; they should not be counted as independent confirmation. The robust score deliberately avoids direct inclusion of all correlated measures.
- Isolation Forest cannot infer magnitude, event location, or time from this input; neither can the robust screening method.
- No LSTM, Transformer, or earthquake-label-trained model is included. Such models should follow a real dataset audit, clear held-out evaluation protocol, and comparison against simple baseline methods to avoid overfitting event hindsight.
- Future evaluation should measure candidate burden per station/day, event-based sensitivity, lead-time distribution, reproducibility across independent events, and environmental false positives. Do not equate isolated anomaly windows with impending earthquakes.

## Tests

`python -m unittest discover -s tests -v` checks DB4 perfect reconstruction, frequency recovery, high-frequency rejection, input validation, CSV/NPZ handling, baseline separation, future-window invariance and an end-to-end synthetic benchmark.
