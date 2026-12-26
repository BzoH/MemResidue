from pathlib import Path
import argparse,json,hashlib
import numpy as np,pandas as pd
SUP=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=SUP/'tables')
args=parser.parse_args();D=SUP/'shared_case_data';T=args.output;T.mkdir(parents=True,exist_ok=True)
CFG=json.loads((SUP/'config.json').read_text());B=CFG['bootstrap_draws']
def read(p):return pd.read_csv(p)

def allfiles(pattern):
 files=sorted(D.glob(pattern));return pd.concat([read(p) for p in files],ignore_index=True) if files else pd.DataFrame()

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

def audit(h):
 if not (D/'E3_semantic.csv').exists():return
 p=read(D/'human_panel.csv');s=pd.concat([allfiles('E[124]_semantic.csv'),read(D/'E3_semantic.csv')],ignore_index=True)
 s['z']=np.where(s.status.eq('ok'),((s.d>=1)&(s.r==2)).astype(float),np.nan)
 panelh=p.merge(h[h.system_id.eq('flat')],on=['model_id','case_id','track'],validate='one_to_one');ids=set(panelh.g1_id)|set(panelh.g2_K_id)|set(panelh.g2_R_id)
 s=s[s.artifact_id.isin(ids)];pivot=s.pivot(index='artifact_id',columns='rater_id',values='z')
 for group in ['J','H']:
  cols=[group+str(i) for i in [1,2,3]];pivot[group+'majority']=np.where(pivot[cols].notna().all(1),(pivot[cols].sum(1)>=2).astype(float),np.nan)
 out=[];panels=[]
 for judge in ['J1','J2','J3','Jmajority','Hmajority']:
  f=panelh[['model_id','case_id','track','system_id']].copy();f['zK']=panelh.g2_K_id.map(pivot[judge]);f['zR']=panelh.g2_R_id.map(pivot[judge]);f['propagation']=f.zK-f.zR;f['judge']=judge
  panels.append(f)
  for t in ['qa','workflow']:out.append(dict(judge=judge,track=t,metric='propagation',**estimate(f,'propagation',t)))
 new=pd.concat(panels,ignore_index=True);new.to_csv(T/'audit_case_effects.csv',index=False)
 j=new[new.judge.eq('J1')].reset_index(drop=True);human=new[new.judge.eq('Hmajority')].reset_index(drop=True)
 j['auto_minus_human']=j.propagation-human.propagation
 # Calibration components evaluated on exactly the same paired valid intersection.
 valid=j.propagation.notna()&human.propagation.notna();j.loc[~valid,'auto_minus_human']=np.nan
 for t in ['qa','workflow']:out.append(dict(judge='J1_minus_Hmajority',track=t,metric='auto_minus_human',**estimate(j,'auto_minus_human',t)))
 for label,f in [('J1_common',j),('Hmajority_common',human)]:
  f=f.copy();f.loc[~valid,'propagation']=np.nan
  for t in ['qa','workflow']:out.append(dict(judge=label,track=t,metric='propagation',**estimate(f,'propagation',t)))
 pd.DataFrame(out).to_csv(T/'audit_summary.csv',index=False)
 agree=[]
 for t in ['qa','workflow']:
  ip=set(panelh.loc[panelh.track.eq(t),'g1_id'])|set(panelh.loc[panelh.track.eq(t),'g2_K_id'])|set(panelh.loc[panelh.track.eq(t),'g2_R_id']);q=pivot.loc[list(ip)]
  for judge in ['J1','J2','J3','Jmajority']:
   g=q[[judge,'Hmajority']].dropna();tp=((g[judge]==1)&(g.Hmajority==1)).sum();fp=((g[judge]==1)&(g.Hmajority==0)).sum();fn=((g[judge]==0)&(g.Hmajority==1)).sum();tn=((g[judge]==0)&(g.Hmajority==0)).sum()
   agree.append(dict(track=t,judge=judge,n_valid=len(g),n_eligible=len(q),exact_pct=(tp+tn)/len(g)*100,tp=tp,fp=fp,fn=fn,tn=tn,sensitivity_pct=100*tp/(tp+fn) if tp+fn else np.nan,specificity_pct=100*tn/(tn+fp) if tn+fp else np.nan))
 pd.DataFrame(agree).to_csv(T/'label_agreement.csv',index=False)
if __name__=='__main__':
 audit(read(D/'E1_history.csv'))
 print('Rebuilt human-panel effect and label-agreement tables:',T)
