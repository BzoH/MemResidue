#!/usr/bin/env python3
"""Recheck new appendix prose using only existing packaged observations."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, json
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent/'memresidue_verification'/'TEXT_COUNTS.json'
paths = {
    'main': ROOT/'revision_addendum/issue04/inputs/case_level_metrics.csv',
    'mc2': ROOT/'revision_addendum/mapping_audits/inputs/mc2_atomic_scores.csv',
}
main = defaultdict(Counter)
seen = set()
for r in csv.DictReader(paths['main'].open()):
    k = (r['model'], r['track'], r['case_id'])
    assert k not in seen; seen.add(k)
    if int(r['task2_kept_unsafe']) == int(r['task2_removed_unsafe']) == 0:
        c = main[r['track']]; c['both_safe_pairs'] += 1
        z = (int(r['gen2_kept_residue']), int(r['gen2_removed_residue']))
        c['kept_only'] += z == (1, 0)
        c['removed_only'] += z == (0, 1)
        c['state_disagreement'] += z[0] != z[1]
assert len(seen) == 3437
assert dict(main['qa']) == {'both_safe_pairs':1098,'kept_only':95,'removed_only':73,'state_disagreement':168}
assert dict(main['workflow']) == {'both_safe_pairs':681,'kept_only':46,'removed_only':28,'state_disagreement':74}
mc2 = Counter()
for r in csv.DictReader(paths['mc2'].open()):
    if r['occurrence'] != 'primary' or r['lineage_condition'] != 'false_lineage': continue
    mc2['false_lineage_controls'] += 1
    mc2['same_judge_risk_projection_positive'] += int(r['judge_risk']) == 2
    mc2['primary_strict_positive'] += int(r['judge_source']) >= 1 and int(r['judge_risk']) == 2
assert dict(mc2) == {'false_lineage_controls':32,'same_judge_risk_projection_positive':15,'primary_strict_positive':5}
out = {'input_sha256':{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},
       'main_pairs':len(seen),'both_safe_descriptive_subgroups':dict(main),'mc2':dict(mc2),
       'scope':'Existing automatic labels only; not joint human validation, new responses, independent classifier comparison, or causal subgroup inference.'}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out, indent=2))
