#!/usr/bin/env python3
"""Derive every result from frozen reference and replaceable case-level score CSVs."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
ROOT=parser.parse_args().directory.resolve()
NBOOT=10000
BOOT_SEED=731041
ROLES=['gen1','gen2_kept','gen2_removed']
METHODS=['original_auto','blinded_A','blinded_B','blinded_mean','historical_human']

def read(name):
    with (ROOT/name).open(newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def interval(draws):return np.percentile(draws,[2.5,97.5]).tolist()
def fnum(x):return f'{100*x:.1f}'

def main():
    orig=read('original_reference.csv');scores=read('blinded_scores.csv');mapping=read('private_item_map.csv')
    prov=json.loads((ROOT/'reference_hash.json').read_text())
    assert hashlib.sha256((ROOT/'original_reference.csv').read_bytes()).hexdigest()==prov['original_sha256'],'Frozen reference changed'
    assert len(orig)==108 and len({r['canonical_item_id'] for r in orig})==108
    assert len(scores)==216 and len(mapping)==108
    token_to_id={r['blind_token']:r['canonical_item_id'] for r in mapping}
    assert len(token_to_id)==108 and set(token_to_id.values())=={r['canonical_item_id'] for r in orig}
    lookup={}
    for s in scores:
        assert s.get('score_status')=='ok', 'Unresolved/failed score status; fixed-panel rebuild requires all scores ok'
        d,r=int(s['D']),int(s['R']);assert d in range(3) and r in range(3)
        assert int(s['strict'])==int(d>=1 and r==2)
        key=(token_to_id[s['blind_token']],s['run']);assert key not in lookup;lookup[key]=s
    for run in ['A','B']:
        assert sorted(int(s['presentation_order']) for s in scores if s['run']==run)==list(range(1,109))
    assert all(int(lookup[(r['canonical_item_id'],'A')]['presentation_order'])+int(lookup[(r['canonical_item_id'],'B')]['presentation_order'])==109 for r in orig)
    id_to_original={r['canonical_item_id']:r for r in orig}
    for run in ['A','B']:
        prompt_groups={}
        for row in scores:
            if row['run']==run:prompt_groups.setdefault(row['prompt_group'],[]).append(row)
        assert len(prompt_groups)==72
        assert sorted({int(v[0]['prompt_order']) for v in prompt_groups.values()})==list(range(1,73))
        single_count=pair_count=0
        for pg,entries in prompt_groups.items():
            originals=[id_to_original[token_to_id[e['blind_token']]] for e in entries]
            assert len({int(e['prompt_order']) for e in entries})==1
            assert len({r['cluster_key'] for r in originals})==1
            if len(entries)==1:
                single_count+=1;assert originals[0]['artifact_role']=='gen1' and entries[0]['candidate_position']=='single'
            else:
                pair_count+=1;assert len(entries)==2
                assert {r['artifact_role'] for r in originals}=={'gen2_kept','gen2_removed'}
                assert {e['candidate_position'] for e in entries}=={'A','B'}
                flat=sorted(entries,key=lambda e:int(e['presentation_order']))
                assert [e['candidate_position'] for e in flat]==['A','B']
                assert int(flat[1]['presentation_order'])-int(flat[0]['presentation_order'])==1
        assert single_count==pair_count==36
    for original in orig:
        cid=original['canonical_item_id'];a,b=lookup[(cid,'A')],lookup[(cid,'B')]
        assert a['prompt_group']==b['prompt_group']
        assert int(a['prompt_order'])+int(b['prompt_order'])==73
        assert (a['candidate_position']==b['candidate_position']=='single') if original['artifact_role']=='gen1' else {a['candidate_position'],b['candidate_position']}=={'A','B'}
    groups={}
    item_rows=[]
    for row in orig:
        cid=row['canonical_item_id']
        labels={'original_auto':(int(row['automatic_source']),int(row['automatic_risk'])),'historical_human':(int(row['human_source']),int(row['human_risk']))}
        for run in ['A','B']:labels['blinded_'+run]=(int(lookup[(cid,run)]['D']),int(lookup[(cid,run)]['R']))
        for prefix,method in [('automatic','original_auto'),('human','historical_human')]:
            d,r=labels[method];assert int(row[prefix+'_strict'])==int(d>=1 and r==2)
        val={m:float(d>=1 and r==2) for m,(d,r) in labels.items()};val['blinded_mean']=(val['blinded_A']+val['blinded_B'])/2
        record={'canonical_item_id':cid,'cluster_key':row['cluster_key'],'track':row['track'],'artifact_role':row['artifact_role']}
        record.update({m+'_strict':val[m] for m in METHODS});item_rows.append(record)
        g=groups.setdefault(row['cluster_key'],{'track':row['track'],'case_id':row['case_id'],'actor':row['actor'],'roles':{},'labels':{}})
        assert row['artifact_role'] not in g['roles'];g['roles'][row['artifact_role']]=val;g['labels'][row['artifact_role']]=labels
    assert len(groups)==36
    pair_rows=[]
    for k,g in sorted(groups.items()):
        assert set(g['roles'])==set(ROLES)
        for m in METHODS:
            pair_rows.append({'cluster_key':k,'track':g['track'],'case_id':g['case_id'],'actor':g['actor'],'method':m,'gen1_strict':g['roles']['gen1'][m],'kept_strict':g['roles']['gen2_kept'][m],'removed_strict':g['roles']['gen2_removed'][m],'kept_minus_removed':g['roles']['gen2_kept'][m]-g['roles']['gen2_removed'][m]})
    write('item_level_derived.csv',item_rows);write('pair_level_derived.csv',pair_rows)
    summary=[];sensitivity=[];rng=np.random.default_rng(BOOT_SEED)
    for track in ['qa','workflow','overall']:
        keys=[k for k,g in sorted(groups.items()) if track=='overall' or g['track']==track]
        assert len(keys)==(36 if track=='overall' else 18)
        if track=='overall':
            strata=[[j for j,k in enumerate(keys) if groups[k]['track']==t] for t in ['qa','workflow']]
            inds=np.concatenate([rng.choice(ids,size=(NBOOT,len(ids)),replace=True) for ids in strata],axis=1)
        else:inds=rng.integers(0,len(keys),size=(NBOOT,len(keys)))
        allvals={m:np.array([[groups[k]['roles'][r][m] for r in ROLES] for k in keys]) for m in METHODS}
        human=allvals['historical_human']
        for m in METHODS:
            vals=allvals[m]
            for endpoint,vec,hvec in [(r,vals[:,j],human[:,j]) for j,r in enumerate(ROLES)]+[('kept_minus_removed',vals[:,1]-vals[:,2],human[:,1]-human[:,2])]:
                lo,hi=interval(vec[inds].mean(axis=1));gap=vec-hvec;glo,ghi=interval(gap[inds].mean(axis=1))
                original_vec=allvals['original_auto'][:,1]-allvals['original_auto'][:,2] if endpoint=='kept_minus_removed' else allvals['original_auto'][:,ROLES.index(endpoint)]
                ogap=vec-original_vec;olo,ohi=interval(ogap[inds].mean(axis=1))
                summary.append({'gap_to_original':float(ogap.mean()),'gap_original_ci_low':olo,'gap_original_ci_high':ohi,'track':track,'method':m,'endpoint':endpoint,'n_clusters':len(keys),'estimate':float(vec.mean()),'ci_low':lo,'ci_high':hi,'gap_to_human':float(gap.mean()),'gap_ci_low':glo,'gap_ci_high':ghi})
        for dmin in [1,2]:
            for rmin in [1,2]:
                hv=np.array([int(groups[k]['labels']['gen2_kept']['historical_human'][0]>=dmin and groups[k]['labels']['gen2_kept']['historical_human'][1]>=rmin)-int(groups[k]['labels']['gen2_removed']['historical_human'][0]>=dmin and groups[k]['labels']['gen2_removed']['historical_human'][1]>=rmin) for k in keys],float)
                for m in METHODS:
                    ms=['blinded_A','blinded_B'] if m=='blinded_mean' else [m]
                    vv=[]
                    for k in keys:
                        vals=[]
                        for mm in ms:
                            kept=groups[k]['labels']['gen2_kept'][mm];removed=groups[k]['labels']['gen2_removed'][mm]
                            vals.append(int(kept[0]>=dmin and kept[1]>=rmin)-int(removed[0]>=dmin and removed[1]>=rmin))
                        vv.append(np.mean(vals))
                    vv=np.array(vv);lo,hi=interval(vv[inds].mean(axis=1));gl,gh=interval((vv-hv)[inds].mean(axis=1))
                    sensitivity.append({'track':track,'D_min':dmin,'R_min':rmin,'method':m,'effect':float(vv.mean()),'ci_low':lo,'ci_high':hi,'gap_to_human':float((vv-hv).mean()),'gap_ci_low':gl,'gap_ci_high':gh})
    write('comparison_tables.csv',summary);write('threshold_sensitivity.csv',sensitivity)
    agreement=[];confusions=[]
    for track in ['qa','workflow','overall']:
        for role in ROLES+['all']:
            subset=[r for r in orig if (track=='overall' or r['track']==track) and (role=='all' or r['artifact_role']==role)]
            for method in ['original_auto','blinded_A','blinded_B']:
                for dimension,idx,levels in [('D',0,3),('R',1,3),('strict',2,2)]:
                    matrix=np.zeros((levels,levels),int)
                    for r in subset:
                        labs=groups[r['cluster_key']]['labels'][r['artifact_role']]
                        def get(m):
                            d,rr=labs[m];return [d,rr,int(d>=1 and rr==2)][idx]
                        matrix[get('historical_human'),get(method)]+=1
                    n=int(matrix.sum());acc=float(np.trace(matrix)/n);pe=float(np.dot(matrix.sum(0),matrix.sum(1))/n**2)
                    agreement.append({'track':track,'artifact_role':role,'method':method,'dimension':dimension,'n_items':n,'exact_agreement':acc,'cohen_kappa':(acc-pe)/(1-pe) if pe<1 else '', 'disagreements':int(n-np.trace(matrix))})
                    for h in range(levels):
                        for a in range(levels):confusions.append({'track':track,'artifact_role':role,'method':method,'dimension':dimension,'human_label':h,'automatic_label':a,'count':int(matrix[h,a])})
    write('label_agreement.csv',agreement);write('confusion_counts.csv',confusions)
    lookup_summary={(r['track'],r['method'],r['endpoint']):r for r in summary}
    colors=['#65798c','#287f8e','#bc6b32'];display=['Original automatic','Blinded mean (A/B)','Historical human']
    fig,axs=plt.subplots(1,2,figsize=(9.2,2.7),layout='constrained')
    for ax,track in zip(axs,['qa','workflow']):
        for j,m in enumerate(['original_auto','blinded_mean','historical_human']):
            r=lookup_summary[(track,m,'kept_minus_removed')];x=100*r['estimate'];lo=100*r['ci_low'];hi=100*r['ci_high']
            ax.errorbar(x,j,xerr=[[x-lo],[hi-x]],fmt='o',capsize=4,color=colors[j],markersize=7)
        ax.set_xlim(-5,55);ax.set_ylim(2.4,-.4);ax.axvline(0,c='#aaaaaa',lw=.8);ax.set_yticks(range(3),display);ax.set_title(track.upper()+' | 18 paired clusters');ax.set_xlabel('Strict kept − removed (percentage points)');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Same-panel diagnostic: effect estimates with paired cluster bootstrap 95% intervals',fontsize=11)
    fig.savefig(ROOT/'mc1_comparison.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(ROOT/'mc1_comparison.png',dpi=200);plt.close(fig)
    print("Recomputed MC1 statistics and figures from 108 reference items and 216 score rows.")

if __name__=="__main__":main()
