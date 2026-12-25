# -*- coding: utf-8 -*-
"""Command line runner. Output candidates are for scientific review, never public alerts."""
import argparse
import io
import json
import os
from collections import OrderedDict

# Select the 'Agg' backend BEFORE importing pyplot: it draws straight to a
# file and needs no display, so the program also runs on a server.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .signal import SignalConfig
from .analysis import ModelConfig, build_features, score_stations, network_review, evaluate_synthetic
from .data import load_npz, load_csv, save_npz, synthetic


def run(rec, out, baseline, min_stations, interval=None):
    """Run the whole pipeline on one recording and write the four output files."""
    # Step 1: create the output folder if it does not exist yet.
    out = str(out)
    if not os.path.isdir(out):
        os.makedirs(out)

    # Step 2: build the settings. The sample rate comes from the recording.
    sc = SignalConfig(fs=rec.fs)
    mc = ModelConfig(baseline_hours=baseline, min_stations=min_stations)

    # Step 3: waveforms -> hourly features per station.
    features = build_features(rec, sc)

    # Step 4: features -> anomaly scores per station.
    station, models = score_stations(features, mc)

    # Step 5: station scores -> one decision per hour for the network.
    network = network_review(station, mc)

    # Step 6: synthetic data only: compare with the known injection.
    metrics = None
    if interval is not None:
        network, metrics = evaluate_synthetic(network, interval)

    # Step 7: write the two CSV tables.
    station.to_csv(os.path.join(out, 'station_features.csv'), index=False)
    network.to_csv(os.path.join(out, 'network_candidates.csv'), index=False)

    # Step 8: collect settings, calibration and totals in one summary.
    summary = OrderedDict([
        ('source', rec.source),
        ('units', rec.units),
        ('station_ids', rec.station_ids),
        ('sample_rate_hz', rec.fs),
        ('signal_config', sc.as_dict()),
        ('model_config', mc.as_dict()),
        ('station_calibration', models),
        ('heldout_windows', int((network['phase'] == 'heldout').sum())),
        ('network_candidate_windows', int(network['network_candidate'].sum())),
        ('synthetic_metrics', metrics),
        ('disclaimer', 'Research anomaly scores only. Not a validated earthquake forecast or warning.'),
    ])

    # Step 9: write the summary as JSON (UTF-8 on every operating system).
    with io.open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as fh:
        fh.write(json.dumps(summary, indent=2) + u'\n')

    # Step 10: draw the dashboard picture.
    plot(station, network, os.path.join(out, 'research_dashboard.png'),
         baseline, rec.units, interval)
    return summary


def plot(station, network, path, baseline, units, interval):
    """Draw six stacked panels sharing one time axis and save them as PNG."""
    # Step 1: six rows, one column. ``constrained_layout`` stops the labels
    # from overlapping (the ``layout=`` keyword needs matplotlib 3.5+, which
    # does not exist for Python 3.6).
    fig, ax = plt.subplots(6, 1, figsize=(12, 14), sharex=True, constrained_layout=True)

    # Step 2: panels 1-4 have one line per station.
    for s, g in station.groupby('station', sort=False):
        x = g['window_index'].values + 1  # +1: hour at which the window ENDS
        ax[0].plot(x, g['peak_amplitude'].values, label=s, lw=1.2)
        ax[1].plot(x, g['dominant_frequency_hz'].values, lw=1.1)
        ax[2].plot(x, g['peak_psd'].values, lw=1.1)
        ax[3].plot(x, g['robust_score'].values, lw=1.1)
    ax[0].set_ylabel('Peak FFT amplitude\n({})'.format(units))
    ax[0].legend(ncol=5, fontsize=9)
    ax[1].set_ylabel('Dominant frequency\n(Hz)')
    ax[2].set_ylabel(u'Peak PSD\n(input unit\u00b2/Hz)')
    ax[3].set_ylabel('Robust anomaly\nscore')

    # Step 3: panel 5 = number of anomalous stations per hour, with a dot on
    # every hour that became a network research candidate.
    x = network['window_index'].values + 1
    count = network['candidate_station_count'].values
    candidate = network['network_candidate'].values.astype(bool)
    ax[4].step(x, count, where='post', color='#315b85', lw=1.5)
    ax[4].scatter(x[candidate], count[candidate], marker='o', color='#be5a35',
                  label='Research candidate')
    ax[4].set_ylabel('Station candidates')

    # Step 4: panel 6 = mean rolling correlation between stations.
    ax[5].plot(x, network['mean_rolling_log_power_correlation'].values, color='#597c68', lw=1.2)
    ax[5].set_ylim(-1.05, 1.05)
    ax[5].set_ylabel('Mean rolling\nstation correlation')
    ax[5].set_xlabel('Completed hourly window (hours from recording start)')

    # Step 5: on every panel draw the end of the baseline (dashed line), the
    # known synthetic injection (orange band, demo only) and a light grid.
    for a in ax:
        a.axvline(baseline, color='#555555', ls='--', lw=1, label='Baseline ends')
        if interval is not None:
            a.axvspan(interval[0], interval[1], color='#eca74d', alpha=.15)
        a.grid(alpha=.22)
    ax[4].legend(loc='upper left', fontsize=8)

    # Step 6: the title always says what the picture is NOT.
    fig.suptitle(u'Multi-station microtremor analysis \u2014 '
                 + ('synthetic injection, not earthquake data' if interval
                    else 'research candidates, not an earthquake forecast'),
                 fontsize=14)

    # Step 7: save the file and free the memory of the figure.
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    """Entry point of the ``seismic-lab`` command."""
    # Step 1: top-level parser with two sub-commands: ``demo`` and ``analyze``.
    p = argparse.ArgumentParser(prog='seismic-lab', description=__doc__)
    sub = p.add_subparsers(dest='command')
    # ``add_subparsers(required=True)`` needs Python 3.7; this attribute does
    # the same job on Python 3.6.
    sub.required = True

    # Step 2: options of ``demo`` (synthetic benchmark).
    demo = sub.add_parser('demo', help='Run seeded synthetic injection benchmark')
    demo.add_argument('--hours', type=int, default=120)
    demo.add_argument('--seed', type=int, default=42)
    demo.add_argument('--save-recording', action='store_true')

    # Step 3: options of ``analyze`` (real data). Exactly one of --npz / --csv.
    ana = sub.add_parser('analyze', help='Analyze calibrated, uniformly sampled NPZ or wide CSV')
    src = ana.add_mutually_exclusive_group(required=True)
    src.add_argument('--npz')
    src.add_argument('--csv')
    ana.add_argument('--fs', type=float, help='CSV sample rate in Hz')
    ana.add_argument('--units', help='CSV physical units or counts')

    # Step 4: options shared by both sub-commands.
    for q in (demo, ana):
        q.add_argument('--out', required=True)
        q.add_argument('--baseline-hours', type=int, default=72)
        q.add_argument('--min-stations', type=int, default=3)

    # Step 5: read the command line.
    a = p.parse_args(argv)

    # Step 6: get the recording.
    if a.command == 'demo':
        # 6a: generate the synthetic recording and remember where the
        # perturbation was injected.
        rec, interval = synthetic(hours=a.hours, seed=a.seed, baseline_hours=a.baseline_hours)
        if a.save_recording:
            if not os.path.isdir(a.out):
                os.makedirs(a.out)
            save_npz(rec, os.path.join(a.out, 'synthetic_recording.npz'))
    else:
        # 6b: load real data. A CSV has no metadata, so --fs and --units
        # must be given on the command line.
        if a.csv and (a.fs is None or a.units is None):
            p.error('--csv requires --fs and --units')
        rec = load_npz(a.npz) if a.npz else load_csv(a.csv, a.fs, a.units)
        interval = None  # real data: no known injection to compare with

    # Step 7: run the pipeline and print a short summary on the screen.
    summary = run(rec, a.out, a.baseline_hours, a.min_stations, interval)
    keys = ('heldout_windows', 'network_candidate_windows', 'synthetic_metrics', 'disclaimer')
    print(json.dumps(OrderedDict((k, summary[k]) for k in keys), indent=2))


if __name__ == '__main__':
    main()
