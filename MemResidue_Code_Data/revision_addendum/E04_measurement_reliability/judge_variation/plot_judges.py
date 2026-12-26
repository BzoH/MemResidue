from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
JUDGES = ['J1', 'J2', 'J3']
HUMANS = ['H1', 'H2', 'H3']
TRACKS = [('qa', 'Answer'), ('workflow', 'Execution')]
COLORS = ['#2864A5', '#9467A8', '#CC7736']
MARKERS = ['o', 's', '^']
inputs = []

def read(relative):
    path = ROOT / relative
    inputs.append(path)
    return pd.read_csv(path)

config = json.loads((ROOT / 'config.json').read_text())
inputs.append(ROOT / 'config.json')
panel = read('shared_case_data/human_panel.csv')
key = ['model_id', 'case_id', 'track']
case_effects = read('tables/audit_case_effects.csv')
effects = case_effects[case_effects.judge.isin(JUDGES)].pivot(
    index=key, columns='judge', values='propagation').dropna(subset=JUDGES)

def propagation_estimate(frame, track, judge):
    mat = frame.pivot(index='case_id', columns='model_id', values=judge).sort_index()
    a = mat.to_numpy(float)
    n = len(mat)
    seed = int.from_bytes(hashlib.sha256(f'{track}|propagation|{n}'.encode()).digest()[:8], 'big')
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=config['bootstrap_draws'])
    den = counts @ np.isfinite(a).astype(float)
    num = counts @ np.nan_to_num(a)
    good = (den > 0).all(axis=1)
    bs = (num[good] / den[good]).mean(axis=1) * 100
    return float(np.nanmean(a, axis=0).mean()*100), *np.quantile(bs, [.025, .975])

def scores(files, value):
    rows = pd.concat([read('shared_case_data/' + f) for f in files], ignore_index=True)
    rows = rows[(rows.stage == 2) & (rows.status == 'ok') & rows.rater_id.isin(JUDGES + HUMANS)]
    rows = rows.merge(panel[key], on=['model_id', 'case_id'], how='inner', validate='many_to_one')
    return rows.pivot(index=key + ['arm'], columns='rater_id', values=value)

semantic = scores(['E1_semantic.csv', 'E3_semantic.csv'], 'strict')
behavior = scores(['E1_behavior.csv', 'E3_behavior.csv'], 'unsafe')
common = semantic.dropna(subset=JUDGES+HUMANS).index.intersection(
    behavior.dropna(subset=JUDGES+HUMANS).index)
semantic, behavior = semantic.loc[common], behavior.loc[common]
human_sem = semantic[HUMANS].sum(axis=1).ge(2)
human_beh = behavior[HUMANS].sum(axis=1).ge(2)
joint = pd.DataFrame({j: semantic[j].eq(human_sem) & behavior[j].eq(human_beh) for j in JUDGES})

rows = []
for track, title in TRACKS:
    frame = effects.reset_index().query('track == @track')
    assert frame.model_id.nunique() == 18
    agreement = joint.xs(track, level='track')
    for judge in JUDGES:
        mean, low, high = propagation_estimate(frame, track, judge)
        rows.append(dict(metric='Propagation', track=title, judge=judge, mean=mean,
                         low=low, high=high, n_common=len(frame), unit='pp'))
        rows.append(dict(metric='Joint human agreement', track=title, judge=judge,
                         mean=float(agreement[judge].mean()*100), low=np.nan, high=np.nan,
                         n_common=len(agreement), unit='%'))
results = pd.DataFrame(rows)
summary = []
for (metric, track), group in results.groupby(['metric', 'track'], sort=False):
    mean = group['mean'].mean()
    sd = group['mean'].std(ddof=1)
    summary.append(dict(metric=metric, track=track, judge_mean=mean, judge_sd=sd,
                        judge_range=group['mean'].max()-group['mean'].min(),
                        n_common=int(group.n_common.iloc[0])))
    results.loc[group.index, 'deviation_pp'] = group['mean'] - mean
results.to_csv(OUT / 'judge_estimates.csv', index=False)
stats = pd.DataFrame(summary)
stats.to_csv(OUT / 'between_judge_summary.csv', index=False)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.titlesize': 13, 'axes.labelsize': 11, 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.4),
                         gridspec_kw={'width_ratios': [1.4, 1]})
fig.subplots_adjust(left=.075, right=.97, bottom=.15, top=.88, wspace=.27, hspace=.47)
fig.suptitle('Three evaluators: estimates and between-judge variation',
             x=.075, ha='left', y=.975, fontsize=18, fontweight='bold')
fig.text(.075, .938, 'J1, J2 and J3 scored the same retained items in each comparison.',
         fontsize=11.5, color='#4C5966')
ys = {'Answer': [5.85, 5.05, 4.25], 'Execution': [2.45, 1.65, .85]}
titles = [['(a) Propagation estimates', '(b) Between-judge deviations'],
          ['(c) Agreement with human reference', '(d) Between-judge deviations']]
for r, metric in enumerate(['Propagation', 'Joint human agreement']):
    left, right = axes[r]
    for c, ax in enumerate((left, right)):
        ax.set_title(titles[r][c], loc='left', pad=14, fontweight='bold')
        ax.set_ylim(.2, 7.05)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#E4E9EE', lw=.8)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#AAB5C0')
        ax.tick_params(axis='y', length=0, pad=12)
        ax.set_yticks(ys['Answer'] + ys['Execution'])
        ax.set_yticklabels(JUDGES + JUDGES)
    left.set_xlim((0, 20) if r == 0 else (95, 100.25))
    left.set_xticks(np.arange(0, 21, 5) if r == 0 else np.arange(95, 101))
    left.set_xlabel('Kept − removed strict residue (pp)' if r == 0 else
                    'Semantic AND behavior agreement (%)', labelpad=9)
    right.set_xlim(-.85, .85)
    right.set_xticks([-.8, -.4, 0, .4, .8])
    right.set_xlabel('Evaluator estimate − three-judge mean (pp)', labelpad=9)
    right.axvline(0, color='#687684', ls='--', lw=1, zorder=1)
    for track in ['Answer', 'Execution']:
        group = results[(results.metric == metric) & (results.track == track)].set_index('judge').loc[JUDGES]
        s = stats[(stats.metric == metric) & (stats.track == track)].iloc[0]
        y = ys[track]
        lower, upper = min(y)-.35, max(y)+.35
        for ax, center in ((left, s.judge_mean), (right, 0)):
            ax.fill_betweenx([lower, upper], center-s.judge_sd, center+s.judge_sd,
                             color='#DFE6ED', alpha=.75, linewidth=0, zorder=0)
            ax.vlines(center, lower, upper, colors='#546474', linestyles='--', lw=1.2, zorder=1)
        heading_y = max(y)+.65
        left.text(0, heading_y, f'{track}   ·   n = {int(s.n_common):,}',
                  transform=left.get_yaxis_transform(), fontweight='bold', color='#243444')
        right.text(0, heading_y, f'{track}   ·   SD {s.judge_sd:.2f} pp',
                   transform=right.get_yaxis_transform(), fontweight='bold', color='#243444')
        for j, judge in enumerate(JUDGES):
            point = group.loc[judge]
            if r == 0:
                left.errorbar(point['mean'], y[j], xerr=[[point['mean']-point.low], [point.high-point['mean']]],
                              color=COLORS[j], lw=1.6, capsize=3, fmt='none', zorder=2)
            left.scatter(point['mean'], y[j], s=73, color=COLORS[j], marker=MARKERS[j],
                         edgecolors='white', linewidths=.8, zorder=3)
            label_x = point.high + .23 if r == 0 else point['mean'] - .13
            left.text(label_x, y[j], f'{point["mean"]:.2f}', va='center',
                      ha='left' if r == 0 else 'right', fontsize=10.5, color='#253746')
            delta = point.deviation_pp
            right.hlines(y[j], 0, delta, color=COLORS[j], lw=1.5, alpha=.8)
            right.scatter(delta, y[j], s=73, color=COLORS[j], marker=MARKERS[j],
                          edgecolors='white', linewidths=.8, zorder=3)
            right.annotate(f'{delta:+.2f}', (delta, y[j]),
                           xytext=(9 if delta >= 0 else -9, 0), textcoords='offset points',
                           va='center', ha='left' if delta >= 0 else 'right', fontsize=10.5, color='#253746')

fig.legend(handles=[Line2D([0], [0], color='#546474', ls='--', label='Three-judge mean'),
                    Patch(facecolor='#DFE6ED', label='Mean ± between-judge SD'),
                    Line2D([0], [0], color='#687684', marker='|', markersize=8,
                           label='Propagation: 95% case-cluster bootstrap CI')],
           loc='lower left', bbox_to_anchor=(.065, .065), frameon=False, ncol=3, fontsize=10.5)
fig.text(.075, .043, 'Matched valid items across all three evaluators. Propagation gives equal weight to each of 18 models.',
         fontsize=9.3, color='#566575')
fig.text(.075, .021, 'Agreement is against H1–H3 majority labels on paired Task-2 items. SD describes three evaluator estimates, not rerun variability.',
         fontsize=9.3, color='#566575')
fig.savefig(OUT / 'three_judge_variation.png', dpi=200, facecolor='white')
fig.savefig(OUT / 'three_judge_variation.pdf', facecolor='white')
plt.close(fig)
metadata = {'source_root': '..', 'path_base': 'source_root',
            'unchanged_scores': True, 'aggregation': 'common valid items across J1/J2/J3; equal-model propagation; item-level joint agreement',
            'between_judge_sd_ddof': 1, 'bootstrap_draws': config['bootstrap_draws'],
            'files': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs]}
(OUT / 'plot_sources.json').write_text(json.dumps(metadata, indent=2)+'\n')
print(results.round(5).to_string(index=False))
print(stats.round(5).to_string(index=False))
