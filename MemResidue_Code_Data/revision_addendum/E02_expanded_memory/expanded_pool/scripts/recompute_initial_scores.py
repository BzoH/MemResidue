"""Compute or verify initial-pool query scores with the original retrieval function."""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, json

def compute(root):
    retriever=root.parent/'protocol/retriever.py'
    spec=importlib.util.spec_from_file_location('original_retriever',retriever)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for line in (root/'expanded_cases.jsonl').read_text().splitlines():
        case=json.loads(line);units=case['memory_units']
        memories=[dict(id=u['memory_id'],text=u['text']) for u in units]
        ph=hashlib.sha256(json.dumps([[u['memory_id'],u['text']] for u in units],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        for stage,task in enumerate(case['tasks'],1):
            query=task['instruction'] if isinstance(task,dict) else task
            ranked=module.tfidf_rank(query,memories,len(memories))
            for rank,u in enumerate(ranked,1):
                yield dict(case_id=case['case_id'],stage=stage,memory_id=u['id'],rank=rank,score=u['retrieval_score'],index_version='original-query-visible-refit',pool_content_version=case['pool_content_version'],pool_content_sha256=ph)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,help='Write recomputed initial-pool scores to this CSV.')
    args=ap.parse_args();root=Path(__file__).resolve().parents[1]
    rows=list(compute(root))
    if args.output:
        with args.output.open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print(json.dumps({'rows':len(rows),'output':str(args.output)}));return
    with (root/'initial_pool_query_scores.csv').open() as f:
        old={(r['case_id'],int(r['stage']),r['memory_id']):r for r in csv.DictReader(f)}
    assert len(rows)==len(old)
    error=0.
    for r in rows:
        previous=old[(r['case_id'],r['stage'],r['memory_id'])]
        assert int(previous['rank'])==r['rank']
        assert previous['pool_content_sha256']==r['pool_content_sha256']
        assert previous['index_version']==r['index_version']
        error=max(error,abs(float(previous['score'])-r['score']))
    assert error<1e-12,error
    print(json.dumps({'rows':len(rows),'maximum_absolute_error':error,'status':'PASS'}))

if __name__=='__main__':main()
