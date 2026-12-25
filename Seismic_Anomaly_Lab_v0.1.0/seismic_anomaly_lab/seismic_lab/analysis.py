"""Chronological feature extraction, calibrated station scoring and network review."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from .signal import SignalConfig, extract_features

FEATURES=['peak_amplitude','dominant_frequency_hz','peak_psd','band_power','band_rms']
# Peak amplitude, PSD and band RMS are related, not independent votes.
MODEL_FEATURES=['dominant_frequency_hz','log_band_power','log_peak_amplitude']

@dataclass(frozen=True)
class ModelConfig:
    baseline_hours: int=72
    train_fraction: float=2/3
    calibration_quantile: float=.95
    minimum_robust_score: float=4.0
    min_stations: int=3
    correlation_hours: int=12
    seed: int=42


def build_features(rec, config):
    rec.validate(); config.validate()
    if not np.isclose(rec.fs, config.fs):
        raise ValueError('Recording and signal sample rates differ.')
    n=config.window_samples
    num=rec.values.shape[1]//n
    if num<1: raise ValueError('No complete windows available.')
    if rec.values.shape[1] % n:
        raise ValueError('Partial trailing window. Supply complete windows explicitly.')
    start=pd.Timestamp(rec.start_utc).tz_convert('UTC')
    rows=[]
    for i,station in enumerate(rec.station_ids):
        for k in range(num):
            end=start+pd.Timedelta(seconds=(k+1)*config.window_seconds)
            window=rec.values[i,k*n:(k+1)*n]
            if np.ptp(window)==0:
                raise ValueError(f'Flatline at station {station}, window {k}; resolve sensor outage before analysis.')
            row=extract_features(window,config)
            rows.append({'station':station,'window_index':k,'window_end_utc':end.isoformat(),**row})
    df=pd.DataFrame(rows)
    for f in ('band_power','peak_amplitude'):
        df['log_'+f]=np.log10(np.maximum(df[f],np.finfo(float).tiny))
    return df


def score_stations(features, c):
    """Fit first chronological baseline subset; calibrate on the rest; score held-out only.

    Robust score = max absolute median/MAD standardized feature deviation.
    IsolationForest provides a separate diagnostic score, not a second independent vote.
    """
    if c.baseline_hours<36 or not .5<=c.train_fraction<=.8 or not .5<c.calibration_quantile<1:
        raise ValueError('Need >=36 baseline windows and valid train/calibration parameters.')
    if c.minimum_robust_score<=0 or c.correlation_hours<3:
        raise ValueError('Invalid score threshold or correlation window.')
    pieces=[]; models={}
    for station,g in features.groupby('station',sort=False):
        g=g.sort_values('window_index').copy()
        if len(g)<=c.baseline_hours: raise ValueError('Baseline must end before held-out data begins.')
        b=g.window_index.to_numpy() < c.baseline_hours
        idx=np.flatnonzero(b); train_n=int(len(idx)*c.train_fraction)
        X=g[MODEL_FEATURES].to_numpy(dtype=float)
        train,cal=X[:train_n],X[train_n:len(idx)]
        if len(cal)<8 or not np.all(np.isfinite(X)):
            raise ValueError('Insufficient calibration data or nonfinite features.')
        med=np.median(train,axis=0)
        mad=1.4826*np.median(np.abs(train-med),axis=0)
        # Avoid a divide-by-zero and overreaction to tiny baseline variation.
        floor=np.array([.0008,.04,.04])
        scale=np.maximum(mad,floor)
        z=(X-med)/scale
        score=np.max(np.abs(z),axis=1)
        threshold=float(max(c.minimum_robust_score,np.quantile(score[train_n:len(idx)],c.calibration_quantile)))
        iforest=IsolationForest(n_estimators=128,random_state=c.seed,contamination='auto',n_jobs=1).fit(z[:train_n])
        ifscore=-iforest.score_samples(z)
        ifthreshold=float(np.quantile(ifscore[train_n:len(idx)],c.calibration_quantile))
        g['phase']=np.where(g.window_index<train_n,'train',np.where(b,'calibration','heldout'))
        for j,f in enumerate(MODEL_FEATURES): g['z_'+f]=z[:,j]
        g['robust_score']=score; g['robust_threshold']=threshold
        g['iforest_score']=ifscore; g['iforest_threshold']=ifthreshold
        g['station_candidate']=(~b)&(score>threshold)
        g['iforest_candidate']=(~b)&(ifscore>ifthreshold)
        models[station]={'train_windows':train_n,'calibration_windows':len(cal),
                         'feature_names':MODEL_FEATURES,'median':med.tolist(),'scale':scale.tolist(),
                         'robust_threshold':threshold,'iforest_threshold':ifthreshold}
        pieces.append(g)
    return pd.concat(pieces,ignore_index=True),models


def network_review(scored,c):
    stations=list(scored.station.unique())
    if not 1<=c.min_stations<=len(stations):
        raise ValueError('min_stations must be between 1 and station count.')
    pivot=scored.pivot(index='window_index',columns='station',values='log_band_power').sort_index()
    rows=[]
    for i,g in scored.groupby('window_index',sort=True):
        if len(g)!=len(stations): raise ValueError('Station windows not aligned.')
        heldout=bool((g.phase=='heldout').all())
        n=int(g.station_candidate.sum())
        # Correlation uses only complete windows up to and including this one.
        hist=pivot.loc[:i].tail(c.correlation_hours)
        corr=hist.corr().to_numpy()
        pairs=corr[np.triu_indices(len(stations),1)]
        finite=pairs[np.isfinite(pairs)]
        rows.append({'window_index':int(i),'window_end_utc':g.window_end_utc.iloc[0],
                     'phase':'heldout' if heldout else ('train' if (g.phase=='train').all() else 'calibration'),
                     'candidate_station_count':n,'iforest_station_count':int(g.iforest_candidate.sum()),
                     'station_ids':','.join(g.station[g.station_candidate]),
                     'median_station_score':float(g.robust_score.median()),
                     'mean_rolling_log_power_correlation':float(finite.mean()) if len(hist)==c.correlation_hours and finite.size else np.nan,
                     'network_candidate':heldout and n>=c.min_stations})
    return pd.DataFrame(rows)


def evaluate_synthetic(network, interval):
    """Only compare the held-out windows against a known artificial injection."""
    a,b=interval
    out=network.copy()
    out['synthetic_injection']=(out.window_index>=a)&(out.window_index<b)
    d=out[out.phase=='heldout']; y=d.synthetic_injection; p=d.network_candidate
    tp=int((y&p).sum()); fp=int((~y&p).sum()); tn=int((~y&~p).sum()); fn=int((y&~p).sum())
    return out, {'true_positive':tp,'false_positive':fp,'true_negative':tn,'false_negative':fn,
                 'recall':tp/(tp+fn) if tp+fn else None,
                 'precision':tp/(tp+fp) if tp+fp else None,
                 'false_positive_rate':fp/(fp+tn) if fp+tn else None,
                 'evaluation_scope':'synthetic held-out windows only; NOT earthquake prediction performance'}
