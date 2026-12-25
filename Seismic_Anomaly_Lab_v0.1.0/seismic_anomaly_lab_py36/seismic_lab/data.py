"""Explicit data provenance and uniform sampling contracts.

This module is responsible for getting waveforms INTO the program:

* ``Recording``  - container holding the waveforms and their metadata
* ``load_npz``   - read a recording from a NumPy .npz file
* ``save_npz``   - write a recording to a NumPy .npz file
* ``load_csv``   - read a recording from a "wide" CSV file
* ``synthetic``  - generate an artificial recording with a known perturbation

Python 3.6 note: the original used ``@dataclass`` (Python 3.7+) and the
``list[str]`` annotation (Python 3.9+). Here ``Recording`` is a plain class.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd


class Recording(object):
    """Aligned multi-station waveforms plus the metadata needed to trust them."""

    def __init__(self, values, station_ids, fs, start_utc, units, source):
        # values      : 2-D array, shape (number_of_stations, number_of_samples)
        # station_ids : list of station names, one per row of ``values``
        # fs          : sample rate in Hz (samples per second)
        # start_utc   : ISO-8601 time of the first sample, WITH a timezone
        # units       : physical units of the samples (e.g. 'm/s' or 'counts')
        # source      : free text describing where the data came from
        self.values = values
        self.station_ids = station_ids
        self.fs = fs
        self.start_utc = start_utc
        self.units = units
        self.source = source

    def validate(self):
        """Raise ValueError if the recording breaks any input contract."""
        # Step 1: the array must be 2-D, non-empty, with one row per station.
        if (self.values.ndim != 2
                or self.values.shape[0] != len(self.station_ids)
                or self.values.shape[1] == 0):
            raise ValueError('Expected nonempty [stations, samples] array.')

        # Step 2: station names must be unique and must not be empty strings.
        if (len(set(self.station_ids)) != len(self.station_ids)
                or any(not s for s in self.station_ids)):
            raise ValueError('Station IDs must be unique and nonempty.')

        # Step 3: the sample rate must be a positive finite number and every
        # sample must be finite. NaN/inf (gaps) are rejected, never filled in.
        if (self.fs <= 0 or not np.isfinite(self.fs)
                or not np.all(np.isfinite(self.values))):
            raise ValueError('Missing/nonfinite samples are rejected; '
                             'do not silently interpolate gaps.')

        # Step 4: units and source are mandatory provenance information.
        if not self.units.strip() or not self.source.strip():
            raise ValueError('Units and source are required.')

        # Step 5: the start time must carry a timezone, so that the window
        # timestamps written to the output files are unambiguous.
        start = pd.Timestamp(self.start_utc)
        if start.tzinfo is None:
            raise ValueError('Start time must include timezone.')


def load_npz(path):
    """Load a recording saved by ``save_npz`` (or built by hand, see README)."""
    # Step 1: open the archive. allow_pickle=False refuses pickled objects,
    # so loading a file can never execute code hidden inside it.
    # str(path) keeps this working when ``path`` is a pathlib.Path.
    with np.load(str(path), allow_pickle=False) as z:
        # Step 2: convert each stored array back to a plain Python type.
        r = Recording(np.asarray(z['values'], dtype=float),
                      [str(s) for s in z['station_ids']],
                      float(z['fs']),
                      str(z['start_utc']),
                      str(z['units']),
                      str(z['source']))
    # Step 3: never return data that was not validated.
    r.validate()
    return r


def save_npz(r, path):
    """Save a recording to a compressed .npz file."""
    # Step 1: refuse to write an invalid recording to disk.
    r.validate()
    # Step 2: store the waveforms and every metadata field under its own key.
    np.savez_compressed(str(path),
                        values=r.values,
                        station_ids=np.asarray(r.station_ids),
                        fs=r.fs,
                        start_utc=r.start_utc,
                        units=r.units,
                        source=r.source)


def load_csv(path, fs, units):
    """Wide CSV: timestamp,station_A,station_B,...; use timezone-bearing ISO8601."""
    # Step 1: read the file and check it has a timestamp column, at least one
    # station column and at least two rows (needed to measure the sample step).
    df = pd.read_csv(str(path))
    if 'timestamp' not in df.columns or len(df) < 2 or len(df.columns) < 2:
        raise ValueError('CSV requires timestamp and one or more station columns.')

    # Step 2: take the timestamp column out of the table as text. What is left
    # in ``df`` is one column per station.
    raw = df.pop('timestamp').astype(str)

    # Step 3: every timestamp must END with an explicit timezone
    # ('Z', '+00:00', '-0530', ...). A time without a zone is ambiguous.
    has_zone = raw.map(lambda s: bool(re.search(r'(?:Z|[+-]\d{2}:?\d{2})$', s)))
    if not has_zone.all():
        raise ValueError('Every CSV timestamp must carry an explicit timezone.')

    # Step 4: parse the text into UTC datetimes.
    ts = pd.to_datetime(raw, utc=True)

    # Step 5: measure the spacing between consecutive samples in seconds.
    # (Elapsed seconds since the first sample works on every pandas version,
    # whatever internal time resolution it uses.)
    elapsed = (ts - ts.iloc[0]).dt.total_seconds().values
    intervals = np.diff(elapsed)

    # Step 6: every spacing must equal 1/fs. A gap, a duplicated row or a
    # wrong sample rate is rejected instead of being silently repaired.
    if not np.allclose(intervals, 1.0 / fs, rtol=0, atol=1e-6):
        raise ValueError('CSV is not strictly uniform; '
                         'check gaps, duplicates and sample rate.')

    # Step 7: build the recording. ``.T`` turns the table (rows = samples,
    # columns = stations) into the [stations, samples] layout used everywhere.
    r = Recording(df.values.astype(float).T,
                  list(df.columns),
                  fs,
                  ts.iloc[0].isoformat(),
                  units,
                  'CSV: {}'.format(Path(str(path)).name))
    r.validate()
    return r


def synthetic(hours=120, fs=2., seed=42, baseline_hours=72):
    """Known injected signal perturbation, not a physical earthquake simulation.

    Returns ``(recording, (onset_hour, finish_hour))``.
    """
    # Step 1: need enough baseline to fit the models and enough held-out
    # hours to contain the injected perturbation.
    if hours < baseline_hours + 24 or baseline_hours < 36:
        raise ValueError('Need >=36 baseline hours and >=24 held-out hours.')

    # Step 2: seeded random generator, so every run gives identical data.
    rng = np.random.default_rng(seed)

    # Step 3: time axes. ``t`` is in seconds, ``h`` is in hours.
    n = int(round(hours * 3600 * fs))
    t = np.arange(n) / fs
    h = t / 3600

    # Step 4: the perturbation starts 6 h after the baseline ends and stops
    # 20 h after it. ``envelope`` is 1 inside that interval and 0 elsewhere.
    # Held-out perturbation deliberately has no physical-time earthquake interpretation.
    onset, finish = baseline_hours + 6, baseline_hours + 20
    injected = (h >= onset) & (h < finish)
    envelope = np.zeros(n)
    envelope[injected] = 1.0

    stations = ['CHD', 'JTG', 'LAY', 'LUX', 'QIX']
    waveforms = []

    # Step 5: slow amplitude variation shared by ALL stations (a 24 h cycle
    # and an 8 h cycle), imitating common environmental noise.
    shared = 1 + .10 * np.sin(2 * np.pi * h / 24) + .05 * np.cos(2 * np.pi * h / 8)

    for i, station in enumerate(stations):
        # Step 6: add a station-specific slow variation on top of the shared one.
        varying = shared * (1 + .06 * np.sin(2 * np.pi * h / (6 + i) + i))

        # Step 7: each station has its own main ("carrier") frequency in Hz.
        carrier = 0.055 + 0.004 * i

        if station == 'LUX':
            # Step 8a: LUX gets a FREQUENCY shift. Its carrier drops from
            # 0.020 Hz to 0.014 Hz during the injection. The phase is the
            # running sum of the instantaneous frequency.
            carrier = .020
            phase = np.cumsum(2 * np.pi * (carrier - .006 * envelope) / fs)
            trace = varying * np.sin(phase)
        else:
            # Step 8b: the other four stations get an AMPLITUDE increase
            # (x3.6) during the injection, at an unchanged frequency.
            trace = varying * (1 + 2.6 * envelope) * np.sin(2 * np.pi * carrier * t + i)

        # Step 9: add two interfering tones: 0.095 Hz (inside the analysis
        # band) and 0.37 Hz (outside it, the filter must remove this one).
        trace += .28 * np.sin(2 * np.pi * .095 * t + i) + .30 * np.sin(2 * np.pi * .37 * t + i)

        # Step 10: add random measurement noise.
        trace += .22 * rng.standard_normal(n)

        # Step 11: store as float32, like a real digitizer export would be.
        waveforms.append(trace.astype('float32'))

    # Step 12: pack everything into a Recording, clearly labelled as synthetic.
    rec = Recording(np.stack(waveforms), stations, fs,
                    '2021-01-01T00:00:00+00:00',
                    'arbitrary synthetic units',
                    'SYNTHETIC seeded perturbation; not actual seismic data')
    return rec, (onset, finish)
