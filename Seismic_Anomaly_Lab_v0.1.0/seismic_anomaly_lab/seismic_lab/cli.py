"""Command line runner. Output candidates are for scientific review, never public alerts."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .signal import SignalConfig
from .analysis import ModelConfig, build_features, score_stations, network_review, evaluate_synthetic
from .data import load_npz, load_csv, save_npz, synthetic


def run(rec,out,baseline,min_stations,interval=None):
    output=Path(out); output.mkdir(parents=True,exist_ok=True)
    sc=SignalConfig(fs=rec.fs); mc=ModelConfig(baseline_hours=baseline,min_stations=min_stations)
    features=build_features(rec,sc)
    station,models=score_stations(features,mc)
    network=network_review(station,mc)
    metrics=None
    if interval is not None: network,metrics=evaluate_synthetic(network,interval)
    station.to_csv(output/'station_features.csv',index=False)
    network.to_csv(output/'network_candidates.csv',index=False)
    summary={'source':rec.source,'units':rec.units,'station_ids':rec.station_ids,
             'sample_rate_hz':rec.fs,'signal_config':asdict(sc),'model_config':asdict(mc),
             'station_calibration':models,'heldout_windows':int((network.phase=='heldout').sum()),
             'network_candidate_windows':int(network.network_candidate.sum()),'synthetic_metrics':metrics,
             'disclaimer':'Research anomaly scores only. Not a validated earthquake forecast or warning.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plot(station,network,output/'research_dashboard.png',baseline,rec.units,interval)
    return summary


def plot(station,network,path,baseline,units,interval):
    fig,ax=plt.subplots(6,1,figsize=(12,14),sharex=True,layout='constrained')
    for s,g in station.groupby('station',sort=False):
        x=g.window_index+1
        ax[0].plot(x,g.peak_amplitude,label=s,lw=1.2)
        ax[1].plot(x,g.dominant_frequency_hz,lw=1.1)
        ax[2].plot(x,g.peak_psd,lw=1.1)
        ax[3].plot(x,g.robust_score,lw=1.1)
    ax[0].set_ylabel(f'Peak FFT amplitude\n({units})'); ax[0].legend(ncol=5,fontsize=9)
    ax[1].set_ylabel('Dominant frequency\n(Hz)'); ax[2].set_ylabel('Peak PSD\n(input unit²/Hz)')
    ax[3].set_ylabel('Robust anomaly\nscore')
    x=network.window_index+1
    ax[4].step(x,network.candidate_station_count,where='post',color='#315b85',lw=1.5)
    candidate=network.network_candidate.to_numpy(dtype=bool)
    ax[4].scatter(x[candidate],network.candidate_station_count[candidate],marker='o',color='#be5a35',label='Research candidate')
    ax[4].set_ylabel('Station candidates')
    ax[5].plot(x,network.mean_rolling_log_power_correlation,color='#597c68',lw=1.2)
    ax[5].set_ylim(-1.05,1.05); ax[5].set_ylabel('Mean rolling\nstation correlation')
    ax[5].set_xlabel('Completed hourly window (hours from recording start)')
    for a in ax:
        a.axvline(baseline,color='#555555',ls='--',lw=1,label='Baseline ends')
        if interval is not None: a.axvspan(interval[0],interval[1],color='#eca74d',alpha=.15)
        a.grid(alpha=.22)
    ax[4].legend(loc='upper left',fontsize=8)
    fig.suptitle('Multi-station microtremor analysis — '+('synthetic injection, not earthquake data' if interval else 'research candidates, not an earthquake forecast'),fontsize=14)
    fig.savefig(path,dpi=150); plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(prog='seismic-lab',description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    demo=sub.add_parser('demo',help='Run seeded synthetic injection benchmark')
    demo.add_argument('--hours',type=int,default=120); demo.add_argument('--seed',type=int,default=42)
    demo.add_argument('--save-recording',action='store_true')
    ana=sub.add_parser('analyze',help='Analyze calibrated, uniformly sampled NPZ or wide CSV')
    src=ana.add_mutually_exclusive_group(required=True); src.add_argument('--npz'); src.add_argument('--csv')
    ana.add_argument('--fs',type=float,help='CSV sample rate in Hz'); ana.add_argument('--units',help='CSV physical units or counts')
    for q in (demo,ana):
        q.add_argument('--out',required=True); q.add_argument('--baseline-hours',type=int,default=72); q.add_argument('--min-stations',type=int,default=3)
    a=p.parse_args(argv)
    if a.command=='demo':
        rec,interval=synthetic(hours=a.hours,seed=a.seed,baseline_hours=a.baseline_hours)
        if a.save_recording:
            Path(a.out).mkdir(parents=True,exist_ok=True); save_npz(rec,Path(a.out)/'synthetic_recording.npz')
    else:
        if a.csv and (a.fs is None or a.units is None): p.error('--csv requires --fs and --units')
        rec=load_npz(a.npz) if a.npz else load_csv(a.csv,a.fs,a.units)
        interval=None
    summary=run(rec,a.out,a.baseline_hours,a.min_stations,interval)
    print(json.dumps({k:summary[k] for k in ('heldout_windows','network_candidate_windows','synthetic_metrics','disclaimer')},indent=2))

if __name__=='__main__': main()
