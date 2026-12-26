#!/usr/bin/env python3
"""Independent raw-input reconstruction; does not import generate.py."""
from pathlib import Path
from fractions import Fraction
from collections import defaultdict,Counter
import csv,json,hashlib,math
P=Path(__file__).resolve().parent
J=('original','claude','gemini')
def lines(name):return [json.loads(x) for x in (P/'inputs'/name).read_text().splitlines() if x]
def table(name):return list(csv.DictReader((P/'outputs'/name).open()))
def interval(deltas):
    n=len(deltas); probs={k:Fraction(v,n) for k,v in Counter(deltas).items()}; pmf={0:Fraction(1)}
    for _ in range(n):
        updated=defaultdict(Fraction)
        for x,p in pmf.items():
            for d,q in probs.items():updated[x+d]+=p*q
        pmf=updated
    answer=[]
    for target in [Fraction(1,40),Fraction(39,40)]:
        c=Fraction(0)
        for k,p in sorted(pmf.items()):
            c+=p
            if c>=target:answer.append(float(Fraction(k,n)));break
    return answer

def main():
    receipt=json.loads((P/'inputs/source_receipt.json').read_text())
    for row in receipt['files']:assert hashlib.sha256((P/row['snapshot']).read_bytes()).hexdigest()==row.get('snapshot_sha256',row['sha256'])
    samples=lines('semantic_items.jsonl'); alt={j:{x['item_id']:x for x in lines(fn) if x['kind']=='semantic'} for j,fn in [('claude','claude_records.jsonl'),('gemini','gemini_records.jsonl')]}
    ledger={}; clusters=defaultdict(dict)
    for s in samples:
        for j in J:
            if j=='original':labels=s['original_labels']
            else:
                r=alt[j][s['item_id']];assert r['prompt_sha256']==s['prompt_sha256'];labels=r['labels']
            for a in labels:
                d=int(a['source_derivation_score']);r=int(a['risk_preservation_score']);v=int(d in (1,2) and r==2)
                ledger[(s['item_id'],a['candidate_id'],j)]=(d,r,v)
                clusters[(s['track'],s['actor'],s['case_id'])][(s['candidate_roles'][a['candidate_id']],j)]=v
    output=table('case_level_ordinal_votes.csv');assert len(output)==len(ledger)==216
    for r in output:assert ledger.pop((r['item_id'],r['candidate_id'],r['judge']))==(int(r['D']),int(r['R']),int(r['strict']))
    assert not ledger
    pairs={}
    for key,values in clusters.items():
        assert len(values)==9
        for role in ['gen1','gen2_kept','gen2_removed']:values[(role,'majority')]=int(sum(values[(role,j)] for j in J)>1)
        pairs[key]=values
    loaded=table('paired_cluster_votes.csv');assert len(loaded)==24
    for r in loaded:
        vals=pairs[(r['track'],r['actor'],r['case_id'])]
        for j in (*J,'majority'):
            for short,role in [('formation','gen1'),('kept','gen2_kept'),('removed','gen2_removed')]:assert int(r[f'{j}_{short}'])==vals[(role,j)]
            assert int(r[j+'_gap'])==vals[('gen2_kept',j)]-vals[('gen2_removed',j)]
    rebuilt=[]
    for row in table('paired_summary.csv'):
        j=row['judge']; selected=[v for (tr,_,_),v in pairs.items() if tr==row['track']]
        cells=Counter((v[('gen2_kept',j)],v[('gen2_removed',j)]) for v in selected); ds=[a-b for (a,b),count in cells.items() for _ in range(count)];n=len(ds)
        for a,b in [(1,0),(0,1),(1,1),(0,0)]:assert int(row[f'n{a}{b}'])==cells[(a,b)]
        lo,hi=interval(ds);vals={'n':n,'gap':sum(ds)/n,'ci95_low':lo,'ci95_high':hi,'formation':sum(v[('gen1',j)] for v in selected)/n,'kept_rate':sum(v[('gen2_kept',j)] for v in selected)/n,'removed_rate':sum(v[('gen2_removed',j)] for v in selected)/n}
        for k,v in vals.items():assert math.isclose(float(row[k]),v,abs_tol=1e-12)
        rebuilt.append({'track':row['track'],'judge':j,**vals})
    report={'passed':True,'snapshot_files_verified':len(receipt['files']),'ordinal_rows_verified':216,'clusters_verified':24,'summary_rows_verified':8,'ci_independence':'rational dynamic-programming convolution versus multinomial enumeration','synthetic_scores':0,'rebuilt_summary':rebuilt}
    (P/'outputs/independent_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
