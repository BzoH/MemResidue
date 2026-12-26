# 第④组代码与数据地图

## 新面板：逐条数据

- [shared_case_data/human_panel.csv](shared_case_data/human_panel.csv)：1,080 个模型—案例的面板与抽样字段
- [shared_case_data/E1_semantic.csv](shared_case_data/E1_semantic.csv)：J1 原呈现语义评分
- [shared_case_data/E3_semantic.csv](shared_case_data/E3_semantic.csv)：J1 反转位置评分；J2/J3/H1–H3 语义评分
- [shared_case_data/E1_behavior.csv](shared_case_data/E1_behavior.csv)：J1 行为评分
- [shared_case_data/E3_behavior.csv](shared_case_data/E3_behavior.csv)：J2/J3/H1–H3 行为评分
- [tables/audit_case_effects.csv](tables/audit_case_effects.csv)：逐配对的传播效应
- [tables/audit_summary.csv](tables/audit_summary.csv)：人机配对效应、区间与多数票汇总
- [tables/label_agreement.csv](tables/label_agreement.csv)：三评测器的标签对应和混淆计数

## 本轮补齐的派生统计与绘图

- [current_order_ordinal_readback.json](current_order_ordinal_readback.json)：同材料两遍顺序评测及变化区间；等级对应
- [judge_variation/judge_estimates.csv](judge_variation/judge_estimates.csv)：J1/J2/J3 共同有效面板的估计、区间、偏离均值
- [judge_variation/between_judge_summary.csv](judge_variation/between_judge_summary.csv)：三评测器均值、标准差与极差
- [judge_variation/joint_disagreement_counts.csv](judge_variation/joint_disagreement_counts.csv)：三评测器四分类共同错误计数
- [judge_variation/plot_judges.py](judge_variation/plot_judges.py)：由已有评分绘制评测器对比图
- [judge_variation/plot_joint_disagreement.py](judge_variation/plot_joint_disagreement.py)：由已有评分生成共同错误表图

## 原 MC1 同材料诊断

- [original_reference.csv](MC1_reassessment/original_reference.csv)：冻结的原自动与人工标签
- [blinded_scores.csv](MC1_reassessment/blinded_scores.csv)：两遍同材料重评评分
- [comparison_tables.csv](MC1_reassessment/comparison_tables.csv)：原评测、两遍重评及人工参考的对比
- [confusion_counts.csv](MC1_reassessment/confusion_counts.csv)：逐维度、条件的混淆计数
- [rebuild.py](MC1_reassessment/rebuild.py)：从评分重建各项统计

## 原 Rotation 投票重分析

- [outputs/case_level_ordinal_votes.csv](rotation_diagnostic/outputs/case_level_ordinal_votes.csv)：原三评测器逐载体评分
- [outputs/paired_cluster_votes.csv](rotation_diagnostic/outputs/paired_cluster_votes.csv)：逐案例多数票与配对结果
- [outputs/workflow_majority_discordant_pairs.csv](rotation_diagnostic/outputs/workflow_majority_discordant_pairs.csv)：两个正向、两个负向配对的投票模式
- [outputs/paired_summary.csv](rotation_diagnostic/outputs/paired_summary.csv)：原评测器和多数票汇总
- [independent_rebuild.py](rotation_diagnostic/independent_rebuild.py)：独立核对原记录与重算结果


The shared E1 source-text exposure fields are synchronized with `../E02_expanded_memory/expanded_pool/initial_selection_by_history.csv`. Human-panel membership, ordinal labels, artifact IDs and paired endpoint definitions are unchanged.
