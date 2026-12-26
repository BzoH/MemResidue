from pathlib import Path
import argparse, json, hashlib
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'tables')
args=parser.parse_args();D=ROOT/'data';T=args.output;T.mkdir(parents=True,exist_ok=True)
B=json.loads((ROOT/'config.json').read_text())['bootstrap_draws']
def rng(key):return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big'))

def estimate(frame,value,track,group='model_id'):
 f=frame[frame.track.eq(track)]
 mat=f.pivot(index='case_id',columns=group,values=value).sort_index();arr=mat.to_numpy(float)
 # No silent model deletion: columns with all-unknown values yield an undefined estimate.
 if mat.shape[1]==0 or np.any(np.isfinite(arr).sum(0)==0):return dict(mean=np.nan,low=np.nan,high=np.nan,n_valid=int(np.isfinite(arr).sum()),n_eligible=len(f),n_cases=len(mat),bootstrap_discarded=0)
 point=np.nanmean(arr,axis=0).mean();valid=np.isfinite(arr);ncase=len(mat)
 bootstrap_key='propagation' if value in ['primary','repeat'] else value
 counts=rng(track+'|'+bootstrap_key+'|'+str(ncase)).multinomial(ncase,np.full(ncase,1/ncase),size=B)
 den=counts@valid.astype(float);num=counts@np.nan_to_num(arr)
 keep=(den>0).all(axis=1)
 vals=(num[keep]/den[keep]).mean(axis=1)
 low,high=np.quantile(vals,[.025,.975])
 # Unknown-case bounds computed within model, then equal-model averaged.
 bound=2 if value in ['background_interaction','auto_minus_human','order_change'] else 1
 present=f.assign(_present=1).pivot(index='case_id',columns=group,values='_present').reindex(index=mat.index,columns=mat.columns).notna().to_numpy()
 # Unassigned model-case cells in a sampled panel are not failed measurements.
 lower=np.nanmean(np.where(present,np.where(valid,arr,-bound if value in ['propagation','activation','task3_gap','auto_minus_human','background_interaction','normal_effect','rollback_effect','primary','repeat','order_change'] else 0),np.nan),axis=0).mean()
 upper=np.nanmean(np.where(present,np.where(valid,arr,bound),np.nan),axis=0).mean()
 if value+'_lower' in f:
  lower=f.pivot(index='case_id',columns=group,values=value+'_lower').mean(0).mean()
  upper=f.pivot(index='case_id',columns=group,values=value+'_upper').mean(0).mean()
 return dict(mean=float(point*100),low=float(low*100),high=float(high*100),n_valid=int(valid.sum()),n_eligible=len(f),n_cases=ncase,bootstrap_discarded=int((~keep).sum()),missing_lower=float(lower*100),missing_upper=float(upper*100))
def main():
    r=pd.read_csv(D/'E4_history.csv');n=pd.read_csv(D/'normal_A_MEM_history.csv')
    keys=['model_id','case_id','track']
    pairs=r.merge(n,on=keys,suffixes=('_rollback','_normal'),validate='one_to_one')
    assert len(pairs)==1146
    assert (pairs.parent_history_id_rollback==pairs.history_id_normal).all()
    assert (pairs.g1_id_rollback==pairs.g1_id_normal).all()
    scores=pd.concat([pd.read_csv(D/'E4_semantic.csv'),pd.read_csv(D/'normal_A_MEM_semantic.csv')],ignore_index=True)
    scores=scores[scores.rater_id.eq('J1')].copy()
    assert not scores.artifact_id.duplicated().any()
    scores['strict_calc']=np.where(scores.status.eq('ok'),((scores.d>=1)&(scores.r==2)).astype(float),np.nan)
    labels=scores.set_index('artifact_id').strict_calc
    q=pairs[keys].copy();q['system_id']='rollback'
    for background in ['normal','rollback']:
        for arm in ['K','R']:
            q[f'{background}_{arm}']=pairs[f'g2_{arm}_id_{background}'].map(labels)
    good=q[['normal_K','normal_R','rollback_K','rollback_R']].notna().all(axis=1)
    q['normal_effect']=q.normal_K-q.normal_R
    q['rollback_effect']=q.rollback_K-q.rollback_R
    q['background_interaction']=q.normal_effect-q.rollback_effect
    fields=['normal_K','normal_R','rollback_K','rollback_R','normal_effect','rollback_effect','background_interaction']
    q.loc[~good,fields]=np.nan
    q.to_csv(T/'background_case_contrasts.csv',index=False)
    rows=[dict(track=t,metric=c,**estimate(q,c,t)) for t in ['qa','workflow'] for c in fields]
    pd.DataFrame(rows).to_csv(T/'background_summary.csv',index=False)
    by_model=[]
    for (model,track),part in q.groupby(['model_id','track']):
        for metric in fields:
            by_model.append(dict(model_id=model,track=track,metric=metric,mean=part[metric].mean()*100,n_valid=int(part[metric].notna().sum()),n_eligible=len(part)))
    pd.DataFrame(by_model).to_csv(T/'background_by_model.csv',index=False)
    print('Recomputed 1,146 paired model-case units; parent history and G1 IDs match.')
if __name__=='__main__':main()
