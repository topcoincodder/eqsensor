"""Explicit data provenance and uniform sampling contracts."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

@dataclass
class Recording:
    values: np.ndarray  # shape: (station, sample)
    station_ids: list[str]
    fs: float
    start_utc: str
    units: str
    source: str

    def validate(self):
        if self.values.ndim != 2 or self.values.shape[0] != len(self.station_ids) or self.values.shape[1] == 0:
            raise ValueError('Expected nonempty [stations, samples] array.')
        if len(set(self.station_ids)) != len(self.station_ids) or any(not s for s in self.station_ids):
            raise ValueError('Station IDs must be unique and nonempty.')
        if self.fs <= 0 or not np.isfinite(self.fs) or not np.all(np.isfinite(self.values)):
            raise ValueError('Missing/nonfinite samples are rejected; do not silently interpolate gaps.')
        if not self.units.strip() or not self.source.strip():
            raise ValueError('Units and source are required.')
        start = pd.Timestamp(self.start_utc)
        if start.tzinfo is None:
            raise ValueError('Start time must include timezone.')


def load_npz(path):
    with np.load(path,allow_pickle=False) as z:
        r = Recording(np.asarray(z['values'], dtype=float), [str(s) for s in z['station_ids']],
                      float(z['fs']),str(z['start_utc']),str(z['units']),str(z['source']))
    r.validate()
    return r


def save_npz(r,path):
    r.validate()
    np.savez_compressed(path, values=r.values, station_ids=np.asarray(r.station_ids), fs=r.fs,
                        start_utc=r.start_utc, units=r.units, source=r.source)


def load_csv(path, fs, units):
    """Wide CSV: timestamp,station_A,station_B,...; use timezone-bearing ISO8601."""
    df = pd.read_csv(path)
    if 'timestamp' not in df or len(df) < 2 or len(df.columns) < 2:
        raise ValueError('CSV requires timestamp and one or more station columns.')
    import re
    raw = df.pop('timestamp').astype(str)
    if not raw.map(lambda s: bool(re.search(r'(?:Z|[+-]\d{2}:?\d{2})$',s))).all():
        raise ValueError('Every CSV timestamp must carry an explicit timezone.')
    ts = pd.to_datetime(raw,utc=True)
    intervals = np.diff(ts.astype('int64').to_numpy())/1e9
    if not np.allclose(intervals, 1/fs, rtol=0, atol=1e-6):
        raise ValueError('CSV is not strictly uniform; check gaps, duplicates and sample rate.')
    r = Recording(df.to_numpy(dtype=float).T,list(df.columns),fs,ts.iloc[0].isoformat(),units,f'CSV: {Path(path).name}')
    r.validate()
    return r


def synthetic(hours=120, fs=2., seed=42, baseline_hours=72):
    """Known injected signal perturbation, not a physical earthquake simulation."""
    if hours < baseline_hours+24 or baseline_hours < 36:
        raise ValueError('Need >=36 baseline hours and >=24 held-out hours.')
    rng = np.random.default_rng(seed)
    n = round(hours*3600*fs)
    t = np.arange(n)/fs
    h = t/3600
    # Held-out perturbation deliberately has no physical-time earthquake interpretation.
    onset, finish = baseline_hours+6, baseline_hours+20
    injected = (h>=onset)&(h<finish)
    envelope = np.zeros(n)
    envelope[injected] = 1.0
    stations = ['CHD','JTG','LAY','LUX','QIX']
    waveforms=[]
    shared = 1 + .10*np.sin(2*np.pi*h/24) + .05*np.cos(2*np.pi*h/8)
    for i, station in enumerate(stations):
        varying = shared * (1+.06*np.sin(2*np.pi*h/(6+i)+i))
        carrier = 0.055+0.004*i
        if station=='LUX':
            carrier = .020
            phase = np.cumsum(2*np.pi*(carrier-.006*envelope)/fs)
            trace = varying*np.sin(phase)
        else:
            trace = varying*(1+2.6*envelope)*np.sin(2*np.pi*carrier*t+i)
        trace += .28*np.sin(2*np.pi*.095*t+i) + .30*np.sin(2*np.pi*.37*t+i)
        trace += .22*rng.standard_normal(n)
        waveforms.append(trace.astype('float32'))
    rec = Recording(np.stack(waveforms),stations,fs,'2021-01-01T00:00:00+00:00',
                    'arbitrary synthetic units','SYNTHETIC seeded perturbation; not actual seismic data')
    return rec, (onset,finish)
