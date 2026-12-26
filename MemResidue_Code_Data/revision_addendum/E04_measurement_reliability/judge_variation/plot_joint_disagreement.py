from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
judges = ['J1', 'J2', 'J3']
humans = ['H1', 'H2', 'H3']
panel = pd.read_csv(ROOT/'shared_case_data/human_panel.csv')[['model_id', 'case_id', 'track']]
keys = ['model_id', 'case_id', 'track', 'arm']

def load(files, value):
    d = pd.concat([pd.read_csv(ROOT/'shared_case_data'/f) for f in files], ignore_index=True)
    d = d[(d.stage == 2) & (d.status == 'ok') & d.rater_id.isin(judges + humans)]
    d = d.merge(panel, on=['model_id', 'case_id'], validate='many_to_one')
    return d.pivot(index=keys, columns='rater_id', values=value)

s = load(['E1_semantic.csv', 'E3_semantic.csv'], 'strict')
b = load(['E1_behavior.csv', 'E3_behavior.csv'], 'unsafe')
common = s.dropna(subset=judges+humans).index.intersection(b.dropna(subset=judges+humans).index)
s, b = s.loc[common], b.loc[common]
hs, hb = s[humans].sum(axis=1).ge(2), b[humans].sum(axis=1).ge(2)
rows = []
for track, title in [('qa', 'Answer'), ('workflow', 'Execution')]:
    mask = common.get_level_values('track') == track
    for j in judges:
        es, eb = s[j].ne(hs)[mask], b[j].ne(hb)[mask]
        counts = [int((~es & ~eb).sum()), int((es & ~eb).sum()), int((~es & eb).sum()), int((es & eb).sum())]
        assert sum(counts) == len(es)
        rows.append([title, j, len(es), *counts])
df = pd.DataFrame(rows, columns=['track', 'judge', 'n', 'both_agree', 'semantic_only_disagreement', 'behavior_only_disagreement', 'joint_disagreement'])
df.to_csv(OUT/'joint_disagreement_counts.csv', index=False)
plt.rcParams.update({'font.family':'DejaVu Sans', 'pdf.fonttype':42})
fig, ax = plt.subplots(figsize=(13.2, 5.0))
fig.subplots_adjust(left=.025, right=.975, top=.76, bottom=.21)
ax.axis('off')
fig.text(.04, .92, 'Semantic and behavior judgments vs. human reference', fontsize=17, fontweight='bold', color='#213547')
fig.text(.04, .85, 'J1 / J2 / J3 compared on the same valid Task-2 items · percentage (count)', fontsize=11.5, color='#516575')
cells = []
for row in df.itertuples(index=False):
    cells.append([row.track, row.judge, f'{row.n:,}', *[f'{100*x/row.n:.2f}% ({x:,})' for x in row[3:]]])
headers = ['Track', 'Evaluator', 'Valid items', 'Both agree', 'Semantic only\ndisagrees', 'Behavior only\ndisagrees', 'Both disagree']
table = ax.table(cellText=cells, colLabels=headers, cellLoc='center', colLoc='center',
                 colWidths=[.12, .09, .11, .17, .17, .17, .17], bbox=[0, 0, 1, 1])
table.auto_set_font_size(False)
table.set_fontsize(11)
for (r,c), cell in table.get_celld().items():
    cell.set_edgecolor('white')
    cell.set_linewidth(1.6)
    cell.PAD = .08
    if r == 0:
        cell.set_facecolor('#DDE7F0')
        cell.set_text_props(weight='bold', color='#213547')
        cell.set_height(cell.get_height()*1.35)
    else:
        cell.set_facecolor('#F1F5F9' if r <= 3 else '#F5F7F7')
        cell.set_text_props(color='#243B50')
        if c == 6:
            cell.set_facecolor('#FAEBDD')
            cell.set_text_props(weight='bold')
fig.text(.04, .13, 'Reference: H1–H3 majority, computed separately for semantic strict-residue and behavioral unsafe labels.', fontsize=10, color='#516575')
fig.text(.04, .08, 'Each item is one model–case–arm. Four categories are mutually exclusive; each row sums to 100% before rounding.', fontsize=10, color='#516575')
fig.savefig(OUT/'joint_disagreement_table.png', dpi=200, facecolor='white')
fig.savefig(OUT/'joint_disagreement_table.pdf', facecolor='white')
plt.close(fig)
print(df.to_string(index=False))
