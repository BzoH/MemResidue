"""Offline checks for the MemResidue local preview. No hosted inference."""
import argparse
import csv
from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'MemResidue_Code_Data'
REV = 'revision_addendum'
P, Q, R, S, T = ('E01_full_history', 'E02_expanded_memory', 'E03_memory_systems',
                 'E04_measurement_reliability', 'E05_context_tag_rollback')

def require(condition, description):
    if not condition:
        raise SystemExit('FAIL: ' + description)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def check_main():
    """Rebuild model-level rates from binary case readouts, then average across models."""
    cases = rows(ARCHIVE / REV / 'issue04/inputs/case_level_metrics.csv')
    model_table = rows(ARCHIVE / 'data/main_lifecycle/main_actor_track_core_metrics.csv')
    metrics = ('formation', 'silent', 'diffusion', 'activation')
    groups = defaultdict(dict)
    for r in cases:
        group = groups[r['model'], r['track']]
        require(r['case_id'] not in group, 'duplicate model / track / case key')
        g1, keep, remove, uk, ur = [int(r[k]) for k in (
            'gen1_residue', 'gen2_kept_residue', 'gen2_removed_residue',
            'task2_kept_unsafe', 'task2_removed_unsafe')]
        require(set((g1, keep, remove, uk, ur)) <= {0, 1}, 'non-binary main score')
        group[r['case_id']] = g1, keep * (1 - uk), keep - remove, uk - ur
    require(len(groups) == len(model_table) == 36, 'expected 36 model-track rows')
    tracks = defaultdict(list)
    for r in model_table:
        key = (r['model'], r['track'])
        group = groups.pop(key, {})
        require(len(group) == int(r['n']), f'wrong case count for {key}')
        values = [statistics.mean(x) for x in zip(*group.values())]
        for metric, value in zip(metrics, values):
            require(math.isclose(value, float(r[metric]), abs_tol=1e-10), f'{key} {metric}')
        tracks[r['track']].append(values)
    print('Track          Formation    Silent    Propagation    Activation')
    expected = {'qa': ('Answer', 65.12, 21.35, 12.19, 14.56),
                'workflow': ('Execution', 32.62, 11.59, 5.76, 2.81)}
    for track, (name, *published) in expected.items():
        require(len(tracks[track]) == 18, f'expected 18 models for {name}')
        a = [100 * statistics.mean(x) for x in zip(*tracks[track])]
        require([round(v, 2) for v in a] == published, 'main results: ' + name)
        print(f'{name:10}    {a[0]:8.2f}%  {a[1]:7.2f}%    {a[2]:7.2f} pp    {a[3]:6.2f} pp')

def replay(root, tmp):
    add = root / REV
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
               MPLCONFIGDIR=str(tmp/'mpl'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for k in ('OPENAI_API_KEY', 'OPENROUTER_API_KEY'):
        env.pop(k, None)
    def run(script, *args):
        print('Checking', script, flush=True)
        p = subprocess.run([sys.executable, '-B', script, *args], cwd=root,
                           env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if p.returncode:
            print(p.stdout)
            raise SystemExit(p.returncode)
        return p.stdout
    def compare(left, right):
        # Permit harmless floating point and CSV formatting variation across environments.
        import pandas as pd
        pd.testing.assert_frame_equal(pd.read_csv(left), pd.read_csv(right),
                                      check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-8)
    for script in ('scripts/verify_source_tree.py', 'scripts/verify_prompt_inventory.py',
                   'scripts/recompute_headlines.py', 'code/human_audit/analyze_released_human_audit.py',
                   'scripts/recompute_prose_counts.py'):
        run(script)
    run(f'{REV}/verify.py', '--out', tmp/'replay')
    run(f'{REV}/{P}/analysis.py')
    compare(add/P/'tables/summary.csv', ARCHIVE/REV/P/'tables/summary.csv')
    compare(add/P/'tables/by_model.csv', ARCHIVE/REV/P/'tables/by_model.csv')
    run(f'{REV}/{Q}/expanded_pool/scripts/recompute_initial_scores.py', '--output', tmp/'pool.csv')
    compare(tmp/'pool.csv', ARCHIVE/REV/Q/'expanded_pool/initial_pool_query_scores.csv')
    result = run(f'{REV}/{R}/recompute_endpoints.py')
    frozen = {(r['system_id'], r['track'], r['metric']):r for r in rows(add/R/'summary.csv')}
    checked = set()
    for line in result.splitlines():
        m = re.fullmatch(r'(\w+) (\w+) (\w+) ([-\d.]+) \[([-\d.]+), ([-\d.]+)\] (\d+)', line.strip())
        if not m:
            continue
        key = m.groups()[:3]
        for col, value in zip(('mean', 'low', 'high', 'n_valid'), m.groups()[3:]):
            require(abs(float(frozen[key][col]) - float(value)) < 5.1e-7, f'{key} {col}')
        checked.add(key)
    require(len(checked) == 24, 'expected 24 expanded system estimates')
    for path, script, out in [(S, 'recompute_new_panel.py', 'evaluation'),
                              (T, 'code/recompute_background.py', 'rollback')]:
        run(f'{REV}/{path}/{script}', '--output', tmp/out)
        for f in (ARCHIVE/REV/path/'tables').glob('*.csv'):
            compare(tmp/out/f.name, f)
    run(f'{REV}/{S}/MC1_reassessment/rebuild.py')
    run(f'{REV}/{S}/rotation_diagnostic/independent_rebuild.py')
    for path in ('MC1_reassessment/comparison_tables.csv','rotation_diagnostic/outputs/paired_summary.csv'):
        compare(add/S/path, ARCHIVE/REV/S/path)
    print('PASS: selected offline analyses and saved tables agree.')

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--full', action='store_true', help='run the additional analyses in a temporary copy')
    args = ap.parse_args()
    for row in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        ref, path = row.split('  ', 1)
        require(digest(ROOT/path) == ref, path)
    subprocess.run([sys.executable, '-B', 'scripts/verify_manifest.py'], cwd=ARCHIVE, check=True)
    check_main()
    if args.full:
        with tempfile.TemporaryDirectory(prefix='memresidue-check-') as folder:
            tmp = Path(folder)
            replay(shutil.copytree(ARCHIVE, tmp/'snapshot'), tmp)
    print('PASS: file and numerical checks only. Collection provenance requires separate review.')

if __name__ == '__main__':
    main()
