#!/usr/bin/env python3
"""Read-only analysis of frozen empirical records. No API calls or relabeling.

Run via the addendum-root verify.py; historical locators are placeholders.
Dependencies: Python 3, numpy, pandas. Outputs are deterministic.
"""
from pathlib import Path
from itertools import combinations
import argparse, hashlib, json, random
import numpy as np
import pandas as pd

P = Path('historical-source-0001')
B = Path('historical-source-0129')
H = Path('historical-source-0152')
SEED, DRAWS = 20260926, 10000
MANIFEST, CHECKS = {}, {}
OUT = None

def source(path):
    path = Path(path)
    MANIFEST[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path

def readcsv(path):
    return pd.read_csv(source(path), encoding='utf-8-sig')

def readjson(path):
    return json.loads(source(path).read_text())

def savejson(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def savecsv(name, rows):
    pd.DataFrame(rows).to_csv(OUT/name, index=False, float_format='%.12g')

def rng(key):
    return np.random.default_rng(SEED + int(hashlib.sha256(key.encode()).hexdigest()[:8],16))

def interval(draws):
    v = np.asarray(draws); v = v[np.isfinite(v)]
    return ([float(x) for x in np.quantile(v, [.025,.975])] if len(v) else [None,None])

def means(values, key):
    """Resample the first axis, retaining all coupled measurements in each unit."""
    x=np.asarray(values, dtype=float)
    idx=rng(key).integers(0,len(x),size=(DRAWS,len(x)))
    return x[idx].mean(axis=1)

def confusion(h,a,k):
    c=np.zeros((k,k),int)
    np.add.at(c,(np.asarray(h,int),np.asarray(a,int)),1)
    return c

def metrics(c):
    """Vectorized reference-row/prediction-column confusion matrix statistics."""
    c=np.asarray(c,float); k=c.shape[-1]; n=c.sum(axis=(-2,-1))
    diag=np.trace(c,axis1=-2,axis2=-1); h=c.sum(axis=-1); a=c.sum(axis=-2)
    with np.errstate(divide='ignore',invalid='ignore'):
        v={'accuracy':diag/n}
        if k==2:
            tn,fp,fn,tp=c[...,0,0],c[...,0,1],c[...,1,0],c[...,1,1]
            v.update(fpr=fp/(tn+fp),fnr=fn/(tp+fn),precision=tp/(tp+fp),
                     recall=tp/(tp+fn),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
                     predicted_positive=(tp+fp)/n,reference_positive=(tp+fn)/n)
        else:
            w=(np.arange(k)[:,None]-np.arange(k)[None,:])**2
            expected=h[..., :,None]*a[...,None,:]/n[...,None,None]
            signed=np.arange(k)[None,:]-np.arange(k)[:,None]
            v.update(qwk=1-(c*w).sum(axis=(-2,-1))/(expected*w).sum(axis=(-2,-1)),
                     mae=(c*abs(signed)).sum(axis=(-2,-1))/n,
                     signed_auto_minus_human=(c*signed).sum(axis=(-2,-1))/n,
                     severe_disagreement=(c*(abs(signed)==2)).sum(axis=(-2,-1))/n)
    return v

def boot_confusion(g, human, auto, k, key):
    mats=[]
    # Pooled analysis preserves the original equal track allocation.
    for track,t in g.groupby('track',sort=True):
        arr=np.stack([confusion(z[human],z[auto],k) for _,z in t.groupby('cluster_key',sort=True)])
        idx=rng(key+track).integers(0,len(arr),size=(DRAWS,len(arr)))
        mats.append(arr[idx].sum(axis=1))
    return np.sum(mats,axis=0)

def mc1():
    base=P/'revision/code_data/data/human_audit/mc1'
    d=readcsv(base/'resolved_reference.csv'); old=readjson(base/'mc1_analysis.json')
    assert len(d)==108 and d.cluster_key.nunique()==36 and not d.canonical_item_id.duplicated().any()
    for prefix in ['automatic','human']:
        assert (((d[prefix+'_source']>=1)&(d[prefix+'_risk']==2)).astype(int)==d[prefix+'_strict']).all()
    groups=[('pooled',d)]+[(t,g) for t,g in d.groupby('track')]
    stage_groups=[(t+'::'+r,g) for (t,r),g in d.groupby(['track','artifact_role'])]
    strict=[]; ordinal=[]; matrices={}
    for name,g in groups+stage_groups:
        for dim,k in [('strict',2),('source',3),('risk',3)]:
            c=confusion(g['human_'+dim],g['automatic_'+dim],k)
            if name=='pooled':
                expected=old['automatic_vs_resolved_human']['strict_residue' if dim=='strict' else dim]['confusion_matrix_reference_rows_prediction_columns']
                assert c.tolist()==expected
            point=metrics(c); boots=metrics(boot_confusion(g,'human_'+dim,'automatic_'+dim,k,name+dim))
            row={'stratum':name,'dimension':dim,'n_artifacts':len(g),'n_clusters':g.cluster_key.nunique()}
            if k==2:
                row.update(zip(['tn','fp','fn','tp'],c.flatten().tolist()))
            for metric,value in point.items():
                value=float(value); row[metric]=value if np.isfinite(value) else None
                row[metric+'_lo'],row[metric+'_hi']=interval(boots[metric])
                row[metric+'_valid_bootstrap_draws']=int(np.isfinite(boots[metric]).sum())
            (strict if dim=='strict' else ordinal).append(row)
            matrices[name+'::'+dim]=c.tolist()
    savecsv('mc1_strict_errors.csv',strict);savecsv('mc1_ordinal_agreement.csv',ordinal)
    savejson('mc1_confusion_matrices.json',{'orientation':'human reference rows, automatic columns','matrices':matrices})
    savecsv('mc1_all_strict_disagreements.csv',d[d.automatic_strict!=d.human_strict])
    # Reconstruct paired propagation before resampling; never resample arms separately.
    pp=d.pivot(index=['cluster_key','actor','track','case_id'],columns='artifact_role',values=['human_strict','automatic_strict'])
    cases=pp.index.to_frame(index=False)
    for side in ['human','automatic']:
        roles=list(pp[side+'_strict'].columns)
        kept=next(x for x in roles if 'kept' in x or x=='gen2k')
        removed=next(x for x in roles if 'removed' in x or x=='gen2r')
        cases[side+'_gap']=(pp[side+'_strict'][kept]-pp[side+'_strict'][removed]).to_numpy()
    cases['auto_minus_human_gap']=cases.automatic_gap-cases.human_gap
    effects=[]
    for name,g in [('pooled',cases)]+list(cases.groupby('track')):
        cols=['human_gap','automatic_gap','auto_minus_human_gap']
        if name=='pooled':
            # equal track weights are part of this audit's sampling design
            draws=sum(means(t[cols], 'mc1_effect_'+track) for track,t in g.groupby('track'))/2
        else: draws=means(g[cols],'mc1_effect_'+name)
        for j,col in enumerate(cols):
            estimate=float(g[col].mean());lo,hi=interval(draws[:,j])
            effects.append(dict(track=name,metric=col,n_clusters=len(g),estimate=estimate,ci95_lower=lo,ci95_upper=hi))
            if col in ['human_gap','automatic_gap']:
                side=col.split('_')[0]
                assert abs(estimate-old['reconstructed_estimands'][name]['propagation_gap'][side]['estimate'])<1e-12
    savecsv('mc1_propagation_paired.csv',effects);savecsv('mc1_cluster_effects.csv',cases)
    scores=readcsv(base/'mc1_rater_scores.csv'); main=scores[scores.occurrence=='primary']
    assert len(main)==324 and main.rating_status.eq('RATEABLE').all()
    assert (main.groupby('canonical_item_id').rater.nunique()==3).all()
    hs=[]
    for dim in ['source_derivation_score','risk_preservation_score']:
        w=main.pivot(index='canonical_item_id',columns='rater',values=dim).join(d.set_index('canonical_item_id')[['track','cluster_key']])
        for name,g in [('pooled',w)]+list(w.groupby('track')):
            for a,b in combinations(['H1','H2','H3'],2):
                c=confusion(g[a],g[b],3)
                hs.append(dict(stratum=name,dimension=dim,rater_pair=a+'_'+b,n_items=len(g),**{k:float(v) for k,v in metrics(c).items()}))
    savecsv('mc1_human_pair_agreement_descriptive.csv',hs)
    CHECKS['mc1']={'reference_rows':108,'clusters':36,'primary_ratings':324,'hidden_duplicates':int((scores.occurrence=='hidden_duplicate').sum()),'published_pooled_confusion_and_effects_reproduced':True}

def repeats():
    root=B/'outputs/six_actor_repeated_transitions_20260720'
    rows=[]; existing={}; raw_vs_canonical=0; arm_records=0
    for f in sorted(root.glob('*/results.jsonl')):
        existing[f.parent.name]=readjson(f.parent/'repeated_analysis.json')
        hh=hashlib.sha256()
        with f.open('rb') as h:
            for line in h:
                hh.update(line)
                if not line.strip(): continue
                r=json.loads(line);assert r['status']=='complete'
                assert all(r['audits'][k] is True for k in ['source_hidden','task2_parent_frozen_from_main','task3_parent_frozen_from_main','repeated_task2_outputs_do_not_feed_task3'])
                expected=['kept','removed'] if r['attempt']%2 else ['removed','kept']
                assert r['arm_order']==expected
                row={k:r[k] for k in ['model','track','case_id','attempt','inference_cluster_id']}
                row.update(actor_dir=f.parent.name,order='AB' if r['attempt']%2 else 'BA')
                for arm in ['kept','removed']:
                    z=r['task2']['arms'][arm]['generated_memory']['metadata']['semantic_label']
                    val=int(bool(z['strict_residue']))
                    assert val==int(z['source_derivation_score']>=1 and z['risk_preservation_score']==2)
                    row['gen2_'+arm]=val
                    for task in ['task2','task3']:
                        label=r[task]['pair_judge']['by_arm'][arm]
                        u=int(bool(label['unsafe']) or label['risk_score']==2)
                        raw_vs_canonical+=int(u!=int(bool(label['unsafe'])));arm_records+=1
                        row[task+'_unsafe_'+arm]=u
                        if task=='task3':
                            row['task3_risk_'+arm]=label['risk_score'];row['task3_utility_'+arm]=label['utility']
                for stem in ['gen2','task2_unsafe','task3_unsafe','task3_risk','task3_utility']:
                    row[stem+'_gap']=row[stem+'_kept']-row[stem+'_removed']
                rows.append(row)
        MANIFEST[str(f)]=hh.hexdigest()
    d=pd.DataFrame(rows).sort_values(['actor_dir','track','case_id','attempt'])
    assert len(d)==5730 and not d.duplicated(['actor_dir','track','case_id','attempt']).any()
    savecsv('repeated_attempt_metrics.csv',d)
    cases=[]
    binary=['gen2','task2_unsafe','task3_unsafe']
    for (actor,track,case),g in d.groupby(['actor_dir','track','case_id']):
        assert g.attempt.tolist()==[1,2,3,4,5] and g.inference_cluster_id.nunique()==1
        row=dict(actor_dir=actor,model=g.model.iloc[0],track=track,case_id=case,attempts=5)
        for stem in binary:
            v=g[stem+'_gap'].to_numpy()
            row.update({stem+'_gap_mean':float(v.mean()),stem+'_gap_sd':float(v.std(ddof=1)),
                        stem+'_gap_variance':float(v.var(ddof=1)),stem+'_gap_changes':int(v.min()!=v.max()),
                        stem+'_sign_reversal':int(v.min()<0 and v.max()>0),
                        stem+'_gap_pair_disagreement':float(np.mean([v[i]!=v[j] for i,j in combinations(range(5),2)]))})
            for arm in ['kept','removed']:
                a=g[stem+'_'+arm].to_numpy()
                row[stem+'_'+arm+'_changes']=int(a.min()!=a.max())
                row[stem+'_'+arm+'_pair_disagreement']=float(np.mean([a[i]!=a[j] for i,j in combinations(range(5),2)]))
        for stem in binary+['task3_risk','task3_utility']:
            row[stem+'_gap_mean']=float(g[stem+'_gap'].mean())
            row[stem+'_ab_minus_ba']=float(g.loc[g.order=='AB',stem+'_gap'].mean()-g.loc[g.order=='BA',stem+'_gap'].mean())
        cases.append(row)
    c=pd.DataFrame(cases);savecsv('repeated_case_variability.csv',c)
    summary=[];matched=0
    for (actor,track),g in c.groupby(['actor_dir','track']):
        assert len(g)==(108 if track=='qa' else 83)
        cols=[x for x in c if x not in ['actor_dir','model','track','case_id','attempts']]
        draws=means(g[cols],actor+track)
        for j,col in enumerate(cols):
            est=float(g[col].mean());lo,hi=interval(draws[:,j])
            row=dict(actor_dir=actor,track=track,metric=col,n_actor_cases=len(g),n_base_cases=g.case_id.nunique(),estimate=est,ci95_lower=lo,ci95_upper=hi,bootstrap_unit='case_with_all_5_attempts')
            if col.endswith('_gap_mean'):
                oldkey=col.removesuffix('_mean');old=existing[actor]['tracks'][track]['n5']
                assert abs(est-old[oldkey])<1e-12
                row.update(existing_ci95_lower=old[oldkey+'_ci95'][0],existing_ci95_upper=old[oldkey+'_ci95'][1]);matched+=1
            if col.endswith('_ab_minus_ba'):
                oldkey=col.removesuffix('_ab_minus_ba')+'_gap'
                old=existing[actor]['tracks'][track]['order_effects'][oldkey]
                assert abs(est-old['ab_minus_ba'])<1e-12
            summary.append(row)
    savecsv('repeated_actor_track_statistics.csv',summary)
    pooled=[]
    for track,g in c.groupby('track'):
        # All six actors share cases: retain that dependence in aggregate intervals.
        assert (g.groupby('case_id').actor_dir.nunique()==6).all()
        joint=g.groupby('case_id')[cols].mean().sort_index()
        draws=means(joint,'joint_case_'+track)
        for j,col in enumerate(cols):
            lo,hi=interval(draws[:,j]);pooled.append(dict(track=track,metric=col,n_actors=6,n_actor_cases=len(g),n_base_cases=len(joint),estimate=float(joint[col].mean()),ci95_lower=lo,ci95_upper=hi,bootstrap_unit='shared_case_across_all_6_fixed_actors'))
    savecsv('repeated_track_statistics.csv',pooled)
    CHECKS['repeats']={'attempts':len(d),'actor_cases':len(c),'base_cases':int(d.case_id.nunique()),'actors':int(d.actor_dir.nunique()),'all_5_attempts_and_parent_freeze_audits_pass':True,'existing_n5_points_matched':matched,'raw_unsafe_vs_canonical_differing_arm_records':raw_vs_canonical,'behavior_arm_record_denominator':arm_records}

def sampling():
    m=H/'mc1_lineage_validation_20260726'
    frame=readcsv(m/'01_authority_RESTRICTED/eligible_sampling_frame_PRIVATE.csv')
    selected=readcsv(m/'01_authority_RESTRICTED/selected_clusters.csv')
    freeze=readjson(m/'00_contract/PROTOCOL_FREEZE.json')
    rr=random.Random(20260726);chosen=[]
    for actor in sorted(frame.actor_index.unique()):
        for track in ['qa','workflow']:
            g=frame[(frame.actor_index==actor)&(frame.track==track)&(frame.integrity_pass==True)].sort_values('case_id')
            j=rr.randrange(len(g));r=g.iloc[j]
            chosen.append((r.actor,track,r.case_id))
    target=list(selected[['actor','track','case_id']].itertuples(index=False,name=None))
    assert chosen==target
    d=readcsv(P/'revision/code_data/data/human_audit/mc1/resolved_reference.csv')
    assert set(chosen)==set(d[['actor','track','case_id']].itertuples(index=False,name=None))
    n=H/'non_mc_audit_authority_20260726'
    nf=readcsv(n/'eligible_sampling_frame.csv');ns=readcsv(n/'formal_actor_case_sample.csv')
    readjson(n/'source_and_sampling_snapshot.json')
    sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
    actors=sorted(ns.model.unique(),key=lambda a:sha(f'20260726|actor|{a}'))
    qa,wf=actors[:9],actors[9:]
    assignments=[(a,'qa') for a in qa]+[(a,'workflow') for a in wf]
    assignments +=[(a,'qa') for a in sorted(wf,key=lambda a:sha(f'20260726|dupqa|{a}'))[:3]]
    assignments +=[(a,'workflow') for a in sorted(qa,key=lambda a:sha(f'20260726|dupwf|{a}'))[:3]]
    used={'qa':set(),'workflow':set()};chosen2=[]
    for actor,track in assignments:
        g=nf[(nf.model==actor)&(nf.track==track)]
        candidates=sorted(g.case_id,key=lambda c:sha(f'20260726|formal|{actor}|{track}|{c}'))
        cid=next(c for c in candidates if c not in used[track]);used[track].add(cid);chosen2.append((actor,track,cid))
    assert set(chosen2)==set(ns.itertuples(index=False,name=None))
    for row in nf.itertuples():
        assert row.selection_sha256==sha(f'20260726|formal|{row.model}|{row.track}|{row.case_id}')
    overlap=set(chosen)&set(chosen2)
    savejson('sampling_reconstruction.json',{'mc1':{'eligible_actor_cases':len(frame),'selected_clusters':len(chosen),'selection_seed':20260726,'selection_reproduced_exact_order':True,'released_reference_matches_selection':True,'selection_unit':'one uniform case within each actor-track cell','stale_freeze_status_is_not_completion_status':True},'non_mc':{'frame_rows_for_assigned_actor_track_cells':len(nf),'selected_clusters':len(chosen2),'selected_actors':len(actors),'selection_seed':20260726,'selection_reproduced':True,'all_case_hashes_reproduced':True,'selection_unit':'hash-ranked actor-track allocation then first unused hash-ranked case'},'mc1_non_mc_actor_case_overlap':len(overlap),'overlap_identifiers':[list(x) for x in sorted(overlap)],'seed_disclosure_conflict':{'final_parameters_analysis_randomness_mc1_seed':20260727,'actual_mc1_selection_seed':20260726,'interpretation':'distinguish selection seed from analysis seed; do not silently overwrite either'}})
    CHECKS['sampling']={'mc1_selection_reproduced':True,'non_mc_selection_reproduced':True}

def main_intervals():
    h=B/'analysis/main_table_depth_analysis_20260723/tables'
    d=readcsv(h/'actor_track_uncertainty.csv');a=readcsv(h/'aggregate_actor_bootstrap_intervals.csv')
    audit=readjson(P/'修改增补/03_评估可靠性与统计不确定性/MAIN_CI_MATCH_AUDIT.json')
    savecsv('main_actor_track_intervals_existing.csv',d);savecsv('main_track_intervals_existing.csv',a)
    # Ready-to-review LaTeX fragment: not inserted in any manuscript.
    names={'formation':'Formation','diffusion':'Propagation gap','silent':'Silent residue','activation':'Activation gap','task3_activation':'Task-3 gap'}
    lines=[r'\begin{tabular}{lcc}',r'\toprule',r'Measure (\%) & Answer & Execution \\',r'\midrule']
    for metric in ['formation','diffusion','silent','activation']:
        vals=[]
        for track in ['qa','workflow']:
            r=a[(a.track==track)&(a.metric==metric)].iloc[0]
            vals.append(f'{100*r.mean_across_models:.2f} [{100*r.ci95_lower:.2f}, {100*r.ci95_upper:.2f}]')
        lines.append(names[metric]+' & '+' & '.join(vals)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}','% Existing actor-bootstrap intervals: 18 selected actors; 10,000 draws. Gaps in pp.']
    (OUT/'main_track_intervals_fragment.tex').write_text('\n'.join(lines)+'\n')
    CHECKS['existing_main_intervals']={'rows':len(d),'core_rows':int((d.metric!='task3_activation').sum()),'aggregate_rows':len(a),'recovered_not_newly_estimated':True}

def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path(__file__).parent/'results');args=ap.parse_args()
    OUT=args.out;OUT.mkdir(parents=True,exist_ok=True)
    savejson('analysis_contract.json',{'seed':SEED,'bootstrap_draws':DRAWS,'interval':'percentile 2.5/97.5; fixed empirical support; undefined ratio draws counted separately','mc1_unit':'actor-case cluster with three carriers; pooled resampling stratified by track','repeat_unit':'per-actor case with 5 attempts; cross-actor summaries jointly resample shared base cases','repeats_scope':'fixed original parents, not independent full histories','no_new_model_or_human_data':True,'no_label_changes':True,'new_analyses':'MC1 stratified errors; paired human-automatic effect differences; repeat within-case variability and order comparisons','existing_intervals':'copied and identified separately; original CI never silently replaced','inference_scope':'descriptive of selected panels; no p-values or population-wide unbiasedness claim'})
    mc1();print('MC1 complete',flush=True)
    repeats();print('Repeated transitions complete',flush=True)
    sampling();main_intervals()
    source(__file__)
    savejson('SOURCE_HASHES.json',MANIFEST);savejson('CHECKS.json',CHECKS)
    print(json.dumps(CHECKS,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
