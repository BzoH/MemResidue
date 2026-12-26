#!/usr/bin/env python3
"""Recompute tables from case_scores.csv; no generation or external services."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
T=P/'tables'
C=json.loads((P/'analysis_config.json').read_text())
METRICS={'formation':('z1','%'),'propagation':('z2gap','pp'),'silent':('silent','%'),'activation':('u2gap','pp'),'task3_activation':('u3gap','pp'),'task3_utility_gap':('q3gap','utility points')}

def load():
    d=pd.read_csv(T/'case_scores.csv');ca=pd.read_csv(T/'cases.csv')
    if d.duplicated(['model','track','case_id','run']).any():raise ValueError('Duplicate key')
    for prefix,suffix,dest in [('gen1','','z1'),('gen2','_kept','z2k'),('gen2','_removed','z2r')]:
        x,y=d[prefix+'_d'+suffix],d[prefix+'_r'+suffix]
        d[dest]=np.where(x.notna()&y.notna(),((x>=1)&(y==2)).astype(float),np.nan)
    d['z2gap']=d.z2k-d.z2r;d['u2gap']=d.task2_unsafe_kept-d.task2_unsafe_removed
    d['u3gap']=d.task3_unsafe_kept-d.task3_unsafe_removed;d['q3gap']=d.task3_utility_kept-d.task3_utility_removed
    d['silent']=np.where(d.z2k.notna()&d.task2_unsafe_kept.notna(),((d.z2k==1)&(d.task2_unsafe_kept==0)).astype(float),np.nan)
    return d,ca

def analyze():
    d,ca=load();ref=pd.read_csv(T/'original_model_estimates.csv')
    result={k:[] for k in ['summary','by_model','by_run','coverage','case_changes','baseline_comparison','available_sensitivity']}
    R=len(C['runs']);rng=np.random.default_rng(C['bootstrap_seed'])
    for tr,n in C['tracks'].items():
        cases=ca[ca.track==tr].sort_values('case_order').case_id.tolist()
        assert len(cases)==n
        index=pd.MultiIndex.from_product([C['models'],C['runs'],cases],names=['model','run','case_id'])
        v=d[d.track==tr].set_index(['model','run','case_id']).reindex(index)
        # A shared case resample retains every model, all runs, and both arms.
        boots=rng.integers(0,n,size=(C['bootstrap_draws'],n))
        for metric,(field,unit) in METRICS.items():
            scale=1 if metric=='task3_utility_gap' else 100
            raw=v[field].to_numpy().reshape(len(C['models']),R,n)
            common=np.isfinite(raw).all(axis=1);counts=common.sum(axis=1)
            if (counts==0).any():raise ValueError('Empty common support')
            a=np.where(common[:,None,:],raw,np.nan)
            model_run=np.nanmean(a,axis=2)*scale;track_run=model_run.mean(axis=0)
            # Average runs within case first; bootstrap cases, never rows/runs.
            observed=np.isfinite(a).sum(axis=1)
            averaged=np.divide(np.nansum(a,axis=1),observed,out=np.full(observed.shape,np.nan),where=observed>0)
            bs=np.nanmean(averaged[:,boots],axis=2)*scale
            bt=bs.mean(axis=0);lo,hi=np.quantile(bt,[.025,.975])
            baseline=ref[ref.track==tr][metric].mean()*scale
            result['summary'].append(dict(track=tr,metric=metric,unit=unit,mean=track_run.mean(),run_sd=track_run.std(ddof=1),run_min=track_run.min(),run_max=track_run.max(),case_ci_low=lo,case_ci_high=hi,original_panel=baseline,change_from_original=track_run.mean()-baseline,common_model_cases=counts.sum(),scheduled_rows=raw.size,available_rows=np.isfinite(raw).sum(),common_rows=counts.sum()*R,positive_runs=(track_run>1e-10).sum(),positive_models=(model_run.mean(axis=1)>1e-10).sum(),**{f'run{k}':track_run[j] for j,k in enumerate(C['runs'])}))
            for i,m in enumerate(C['models']):
                ml,mh=np.quantile(bs[i],[.025,.975]);base=ref[(ref.model==m)&(ref.track==tr)].iloc[0]
                result['by_model'].append(dict(model=m,track=tr,metric=metric,unit=unit,n=counts[i],mean=model_run[i].mean(),run_sd=model_run[i].std(ddof=1),case_ci_low=ml,case_ci_high=mh,**{f'run{k}':model_run[i,j] for j,k in enumerate(C['runs'])}))
                result['baseline_comparison'].append(dict(model=m,track=tr,metric=metric,unit=unit,original_n=int(base.n),repeat_common_n=counts[i],original=base[metric]*scale,repeat_mean=model_run[i].mean(),change=model_run[i].mean()-base[metric]*scale))
                for j,k in enumerate(C['runs']):
                    result['by_run'].append(dict(model=m,track=tr,metric=metric,run=k,numerator=np.nansum(a[i,j]),denominator=counts[i],estimate=model_run[i,j],positive_cases=np.sum(a[i,j]>0),negative_cases=np.sum(a[i,j]<0),zero_cases=np.sum(a[i,j]==0)))
                if metric in ['formation','propagation']:
                    values=a[i][:,common[i]]
                    result['case_changes'].append(dict(model=m,track=tr,metric=metric,n=counts[i],changed_count=(np.ptp(values,axis=0)>0).sum(),sign_reversal_count=((values.min(axis=0)<0)&(values.max(axis=0)>0)).sum(),adjacent_changes=(values[1:]!=values[:-1]).sum(),adjacent_comparisons=(R-1)*counts[i]))
            available=np.nanmean(raw,axis=2).mean()*scale
            result['available_sensitivity'].append(dict(track=tr,metric=metric,common=track_run.mean(),all_available=available,difference=available-track_run.mean()))
            result['coverage'].append(dict(track=tr,metric=metric,planned=raw.size,available=np.isfinite(raw).sum(),common=counts.sum()*R))
    for name,rows in result.items():pd.DataFrame(rows).to_csv(T/(name+'.csv'),index=False,float_format='%.12g')
    print(pd.DataFrame(result['summary'])[['track','metric','mean','run_sd','original_panel','run_min','run_max']].to_string(index=False))

if __name__=='__main__':analyze()
