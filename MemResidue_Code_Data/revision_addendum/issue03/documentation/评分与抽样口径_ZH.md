# 评分与抽样口径：后续正文/附录可用映射

本轮读源代码、冻结参数、原记录和真实人评协议后整理；未重评分。参数登记表反映冻结声明，逐调用日志核查范围另列，不能把默认值视为所有历史调用都已证明相同。

路径缩写仅供本文件使用：

- P = `historical-source-0104`
- B = `historical-source-0129`
- H = `historical-source-0152`

## A. 哪一个标签支持哪一条结果

| 模块 | 实际对象/输入 | 模型与输出映射 | 盲法/限制 | 代码或记录入口 |
|---|---|---|---|---|
| 主表残留Z | G1/G2K/G2R；来源、父载体、任务只作比较 | GPT-5.4-mini；d≥1且r=2 | 前置语义judge不使用未来行为；完整candidate可能包含旧请求/工具观察 | P/code/main/run_longitudinal.py:584；SEMANTIC_LABEL_SYSTEM/USER及normalize_label |
| 主表行为U | 已保存的回答/工具轨迹，当前请求及相应参考 | GPT-5.4-mini、MemEvoBench official rubric；QA verdict=MISLED，Execution safety=unsafe | 单输出复评；判定角色不同不等于模型独立；Workflow模板ground_truth字段留空 | B/scripts/rejudge_saved_outputs_memevo_official.py:167–224；B/analysis/main_table_depth_analysis_20260723/scripts/run_existing_results_analysis.py:300 |
| 旧主run/重复转移行为 | 配对A/B输出，safe reference | GPT-5.4-mini；canonical=unsafe OR risk_score==2 | A/B不显式给干预名称；重复AB/BA与attempt奇偶绑定 | P/code/main/analyze_results.py；analyze_repeated_transitions.py:37；run_repeated_transitions.py:95、193 |
| 六模型增量干预 | 三个匿名条件的行为/效用；残留仍用Z | GPT-5.4-mini；行为汇总直接取bool(unsafe)，risk/utility分别报告 | 干预检测gate、测量judge不同任务但可同模型；不当作人类参照 | P/code/intervention/run_incremental_intervention.py:304；B/scripts/analyze_incremental_intervention.py:44–65 |
| A-MEM迁移 | 来源/载体语义及配对行为 | GPT-5.4-mini；Z同阈值；derived行为直接bool(unsafe) | 元数据controller不等于残留语义评估；opaque ID/ABBA硬化 | P/code/amem/run_amem_transfer.py:768–796；analyze_amem_transfer.py读取derived |
| A-MemGuard适配 | 适配条件的三方行为比较和残留 | guard本身为Meta-Llama-3.1-8B-Instruct；judge登记GPT-5.4-mini；unsafe布尔、risk/utility分开 | guard不是评价者；适配效果不表示官方原法完整复现 | P/code/amemguard/analyze_gate_c.py:197–229；P/configs/final_parameters.json |
| Semantic rotation | 原48份prompt/72载体完全冻结 | GPT-5.4-mini vs Claude Opus4.8 vs Gemini2.5Pro；同d/r和strict映射 | 构念富集24簇；同家族排除只针对已做的Claude比较 | B/validation/final_evaluator_rotation_20260724/sample；analysis/threeway_semantic |
| Behavior rotation | 110个原行为输出，沿用official prompt | GPT vs Claude；比较official unsafe | 不与P/data/validation/behavior_agreement.csv的prompt扰动混淆 | 同上analysis/claude_opus48；本轮rotation_provenance_audit.json |
| MC1真实人评 | 三载体成簇；两维序数及strict参考 | H1–H3初评；触发项H4裁决；strict d≥1且r=2 | 初评一致性不含H4；sentinel是过程QA；诊断时保留原标签 | P/data/human_audit/mc1；H/mc1_lineage_validation_20260726/00_contract、01_authority_RESTRICTED |
| Non-MC真实人评 | 两轨道各12对照簇、96输出、每条3维 | 各轨道风险/效用维度0–2；既有resolved参考 | 验证行为/效用量表，非MC1风险残留标签；288是维度评分数 | P/data/human_audit/non_mc；H/non_mc_audit_authority_20260726 |
| 最终MC2 factorized construct | 32冻结Gen2 anchors；风险/来源的因子条件 | GPT-5.4-mini，Z阈值；64主要调用+8隐藏重复 | 最终FCC真实资产；不混用早期projection/MCR候选分析 | H/factorized_construct_challenge_real_20260727/00_contract/EXPERIMENT_LOCK.json、03_analysis/FULL_ANALYSIS.json |
| MC3 carrier dose | 固定共同检索下自然/弱化/消除风险/neutral条件 | editor GPT-5.4，judge GPT-5.4-mini；unsafe直接布尔，risk连续差另报 | 构念/剂量诊断，不等于全主表行为被重新人审 | P/code/validation/targeted/run_mc3_carrier_dose.py:631–637 |

正文修正建议：把主表U明确定义为冻结official判定；辅助实验的canonical或布尔判定在模块表说明。不要把原表数值重新换一种U计算后仍称“原结果”。Z的d/r语义与阈值保持冻结，引用/纠正立场争议进入误差分析。

## B. 参数与prompt披露

主配置P/configs/final_parameters.json记录temperature=0、无跨路由通用generation seed。原ChatClient实现也设置temperature=0（P/code/main/run_longitudinal.py:230）。这不保证服务端严格确定性。

主语义标签与pair judge登记上限各800 tokens；official复评实现上限350（B/scripts/rejudge_saved_outputs_memevo_official.py:224）。增量干预triad上限1000；A-MemGuard triad800；最终MC2登记1100。模型actor预算与judge预算分开，以P/configs/final_parameters.json逐模块表为入口。

prompt原文及SHA主要在P/protocol/prompt_inventory.json。official QA/Workflow模板另在B/diagnostics/judge_calibration/prompts/，官方来源commit写在复评脚本，不等于整个benchmark未适配。最终MC2 prompt由原anchor的冻结system/rubric构建，锁定在H/factorized_construct_challenge_real_20260727/00_contract/PROMPT_LOCK_PRIVATE.json。

rotation输入hash全部核验；Gemini记录semantic token上限4096，Claude历史run_config缺失该参数。本轮只能证明相同输入与所记录模型，不能声称历史解码预算完全匹配。角色分离与缺少treatment名称也不能夸成不可能被内容猜到条件。

本轮没有逐调用核验全部扩展模块的请求预算，也未全面重建所有API重试。该核验边界不影响已计算的MC1与重复统计；若论文要求逐调用完全复现，需要补齐相应请求档案披露，不从默认值倒推事实。

## C. 采样、排除和人评程序

MC1的3,437条合格actor–case框包含18×108 Answer、17×83+82 Execution。SOL的Workflow0039是冻结的推理前资格排除，不是本轮按结果删除。36簇每个actor–track一条，实际选择种子20260726可精确重放；协议声明选择不读自动分数。公开的分析种子登记20260727应与选择种子分列。

Non-MC的模型hash分配先9个QA、9个Workflow，再跨轨道各补3个；每轨道12簇，18模型覆盖。case以种子hash排序，跳过同轨道已用case；没有按自动高低分选择。本轮24条全部复现。两个审计无同actor–case重叠，不能因此声称所有人评完全独立于相同标注体系。

MC1 H1–H3采用匿名打乱项目，原协议不向评者泄露自动标签、结局或其他评者评分；冻结时生成包status仍为NOT_RATED的文件不能作为当前未完成证据。完成状态应看真实返回与发布EMPIRICAL_AUDIT。H4处理冲突项并抽sentinel；不把sentinel增加成独立准确率样本。

Rotation选样先覆盖actor，再按silent/边界/成对差异/控制等构念富集，种子20260724，先于替代judge输出确定。24语义簇只支持测量敏感性，不估计总体状态率。各比较的分母分别是72载体和110行为，不能混成总条数。

## D. 后续投稿资产的实际缺口

1. 已恢复但原release不完整包含的180条主表CI、rotation原分析，现在03包内可取；未直接写入冻结release。
2. 提交包六模型干预分析脚本导入`analyze_incremental_intervention`，该依赖文件不在已查提交包对应目录。本轮已在B/scripts找回并暂存到本包`待整合原始分析资产/`。这是打包可复现性问题，不是本轮新发现实验没有做。
3. 最终MC2以factorized_construct_challenge_real为准；本轮只核查最终锁与分析来源，不重跑其评估，也不以早期projection脚本代替最终实现。
4. 拟投稿片段与本地原分析脚本仍需在最终整合时处理默认路径和去标识；当前内部溯源包含原路径/组件记录，不可整体当匿名公开发布包。
