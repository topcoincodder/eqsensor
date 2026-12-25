# Seismic Anomaly Lab v0.1.0 — Python 3.6 port

This folder is a Python 3.6 compatible re-implementation of `../seismic_anomaly_lab`.
The method, the default settings and the output files are the same; only the
language features and library calls that need a newer Python were replaced.
Every step of the code is commented.

**This is not an earthquake predictor or emergency alert system.** All scientific
limits described in the original `README.md` apply unchanged.

## Quick start (Python 3.6)

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt # newest library versions that support 3.6
pip install -e .
python -m unittest discover -s tests -v
seismic-lab demo --out output/demo
```

Without installing the package, the same commands work from this folder as
`python -m seismic_lab.cli demo --out output/demo`.

Real data is analysed exactly as in the original:

```bash
seismic-lab analyze --npz recording.npz --baseline-hours 240 --out output/real
seismic-lab analyze --csv recording.csv --fs 2 --units "m/s" --baseline-hours 240 --out output/real
```

## Files

| File | Purpose |
| --- | --- |
| `seismic_lab/data.py` | `Recording` container, NPZ/CSV loading, synthetic generator |
| `seismic_lab/signal.py` | DB4 wavelet transform, bandpass filter, FFT/PSD features |
| `seismic_lab/analysis.py` | Hourly features, per-station scoring, network review, synthetic evaluation |
| `seismic_lab/cli.py` | `seismic-lab` command, output files, dashboard plot |
| `tests/test_lab.py` | The same 13 tests as the original |
| `setup.py`, `requirements.txt` | Installation for Python 3.6 |

## What was changed for Python 3.6

| Original (Python 3.10+) | This port | Reason |
| --- | --- | --- |
| `@dataclass` for `Recording`, `SignalConfig`, `ModelConfig` | plain classes with `__init__` and `as_dict()` | `dataclasses` is in the standard library only from 3.7 |
| `station_ids: list[str]` | no annotation | `list[str]` needs 3.9 |
| `add_subparsers(dest=..., required=True)` | `sub.required = True` | the `required` keyword needs 3.7 |
| `plt.subplots(..., layout='constrained')` | `constrained_layout=True` | `layout=` needs matplotlib 3.5; 3.6 stops at matplotlib 3.3 |
| `ts.astype('int64')` for CSV sample spacing | elapsed seconds via `.dt.total_seconds()` | independent of the pandas version |
| `pyproject.toml` (setuptools >= 65) | `setup.py` | setuptools for 3.6 stops at 59.6 |
| `.to_numpy()` | `.values` | works on every pandas version |
| plain `dict` results | `OrderedDict` | key order is only guaranteed by the language from 3.7 |

The config classes are no longer frozen (immutable); nothing in the code modifies them.
