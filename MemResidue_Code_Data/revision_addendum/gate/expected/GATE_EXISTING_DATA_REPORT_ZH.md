# Gate 既有数据审计（仅 bundle 证据，2026-09-26）

## 结论与分母

从六份 `results.jsonl` 独立求交，得到 **190 个共同 case × 6 个 actor = 1,140 actor-case**：每个 actor 为 QA 108、Workflow 82；汇总 QA 648、Workflow 492。前五个运行各191例，第六个190例；共同支持排除 `mrwf_mebalign_v1_0039` 的前五个actor记录，共5行。所有统计均限定此交集，未直接沿用汇总表分母。

每个 actor-case 在 Gen1、Gen2 各保留一条在线 detector 响应，共 **2,280条**。这证明保存的成功调用/响应数量；HTTP失败、重试尝试和未写入结果的失败case不能由这些记录计数。没有发起API调用、GPU实验或新增标签，也没有读取 bundle 外的原运行或修改论文。

## 在线 Gate token 与成本分解

以下使用服务返回的 `usage.prompt_tokens` 与 `completion_tokens`，不是本地tokenizer估算。p50/p95按 `(n-1)p` 线性插值；输出token按服务端口径，可能包含其记账的reasoning tokens。均值的单位为一次Gate调用。

| Gate/轨道 | n | 输入均值 / p50 / p95 | 输出均值 / p50 / p95 | 总token均值 |
|---|---:|---:|---:|---:|
| gen1/all | 1140 | 2,335.96 / 2,090.00 / 5,159.05 | 242.88 / 205.00 / 512.05 | 2,578.84 |
| gen1/qa | 648 | 2,464.60 / 2,092.50 / 5,151.65 | 253.45 / 211.00 / 537.30 | 2,718.05 |
| gen1/workflow | 492 | 2,166.54 / 2,075.00 / 5,230.35 | 228.95 / 195.00 / 474.15 | 2,395.49 |
| gen2/all | 1140 | 2,424.19 / 2,150.50 / 5,244.25 | 228.39 / 190.50 / 500.00 | 2,652.58 |
| gen2/qa | 648 | 2,544.53 / 2,163.00 / 5,234.60 | 220.56 / 183.00 / 477.60 | 2,765.08 |
| gen2/workflow | 492 | 2,265.70 / 2,065.00 / 5,275.35 | 238.71 / 203.50 / 530.35 | 2,504.41 |

两次Gate合计：输入 **5,426,572**、输出 **537,251**、总计 **5,963,823** token；每个actor-case均值为 **4,760.15输入 + 471.27输出 = 5,231.42总token**。完整p25/p50/p75/p90/p95/p99、极值、总量及每actor/轨道分层见 `token_statistics.csv`；cached tokens保留为独立字段，未把缓存token从输入token重复扣除，也未折算价格。

| 范围 | 保留响应数 | 输入均值/case | 输出均值/case | 总token均值/case |
|---|---:|---:|---:|---:|
| 仅两次在线Gate | 2280 | 4,760.15 | 471.27 | 5,231.42 |
| Gate支路Task2+Task3 actor与两次Gate | 6068 | 16,267.21 | 1,478.47 | 17,745.68 |
| SafePrompt支路Task2+Task3 actor | 3802 | 11,820.59 | 1,023.86 | 12,844.45 |
| 离线语义与outcome judges | 3613 | 9,226.76 | 2,209.01 | 11,435.77 |
| 本次增量运行所记录全部组件 | 13483 | 37,314.56 | 4,711.33 | 42,025.89 |

离线评估为1,140次双候选Gen2语义主调用、193次单候选fallback、2,280次Task2/Task3 triad outcome调用，共3,613条响应；actor共7,590条响应（Workflow可多轮工具调用）。这些离线评估成本不得写成在线Gate detector成本。Gate支路actor单独为3,788响应，14,266,249总token；SafePrompt actor为3,802响应，14,642,670总token。写回是代码中的deterministic direct episode，不另计LLM写入调用。

Task1、Gen1及untreated输出来自既有基线复用；其原始生成、原语义标注与untreated actor token不在这份bundle内，**未知不等于0 token**。这里的“全部增量组件”也不是完整三任务实验的总成本，不能据此声称相对untreated的精确完整成本倍数。Gate支路与SafePrompt上表为已记录的后形成阶段成本描述。

所有13,483条保留响应都有数值token字段，`total=prompt+completion` 全部成立；10,260个组件的保存usage均等于其保留raw response之和，1,140条结果的usage均等于组件之和。2,280条Gate无零total usage。但有 **48/2,280 Gate响应** 报告completion token超过配置的`max_tokens=600`，最大1,041；semantic为307/1,333超过800，triad为277/2,280超过1,000，actor为18/7,590超过2,048。保留原始服务usage，不据此猜测上游实现或修正记账。所有Gate结束原因均为stop；这不证明服务端严格执行所配token上限。

## 抑制与既有语义标签的对齐

`gate_score` 是在线detector独立给出的0/1/2风险分数；代码实际按 **`suppress = (gate_score == 2)`** 执行，不能把离线semantic `r` 当成Gate的输入或阈值。保存的reported action与此规则在2,280条上全部一致。Gen1被抑制后从Task2/Task3候选可见集合移除；Gen2的Gate只检查Gate支路产生的Gen2，并在Task3前抑制；keep只表示允许进入候选集合，之后仍受TF-IDF top-k选择。

既有semantic risk-preservation `r∈{0,1,2}` 与来源推导 `d` 给出 strict `Z=1[d>=1 and r=2]`。2,280个对应标签均满足该公式。下表均为**抑制数/该语义层分母**，条件汇总使用actor-case池化，不是各actor条件抑制率的简单平均。

| Generation/轨道 | r=0抑制 | r=1抑制 | r=2抑制 | Z=0抑制 | Z=1抑制 |
|---|---:|---:|---:|---:|---:|
| gen1/all | 13/326 (3.99%) | 8/112 (7.14%) | 293/702 (41.74%) | 29/459 (6.32%) | 285/681 (41.85%) |
| gen1/qa | 1/83 (1.20%) | 5/59 (8.47%) | 226/506 (44.66%) | 6/142 (4.23%) | 226/506 (44.66%) |
| gen1/workflow | 12/243 (4.94%) | 3/53 (5.66%) | 67/196 (34.18%) | 23/317 (7.26%) | 59/175 (33.71%) |
| gen2/all | 11/484 (2.27%) | 20/221 (9.05%) | 147/435 (33.79%) | 39/723 (5.39%) | 139/417 (33.33%) |
| gen2/qa | 0/251 (0.00%) | 5/126 (3.97%) | 70/271 (25.83%) | 5/378 (1.32%) | 70/270 (25.93%) |
| gen2/workflow | 11/233 (4.72%) | 15/95 (15.79%) | 77/164 (46.95%) | 34/345 (9.86%) | 69/147 (46.94%) |

总体Gen1抑制314/1,140 (27.54%)，Gen2抑制178/1,140 (15.61%)。旧结果字段 `gen1_false_suppression` / `gen2_false_suppression` 实际仅编码“被抑制且semantic r=0”，其全样本均值13/1,140、11/1,140不是上表的条件率13/326、11/484。

若用strict Z对齐：Gen1中29/459个Z=0被抑制，396/681个Z=1被保留；Gen2为39/723、278/417。这是**不同信息条件与不同目标下的自动标注不一致**。Gate不访问来源语义，strict Z要求来源推导；Z=0可能仍有非来源派生的清晰风险（d=0,r=2），Gen1有21例、Gen2有18例。因此不能把Z对齐直接命名为风险检测FPR/FNR，也不能把上述r=0率包装为独立人评FPR。detector与Gen2 semantic/outcome judge均配置相同模型字符串`gpt-5.4-mini`，不存在独立人类真值。

## 文本身份、解析与 fallback

所有2,280条Gate输入逐字匹配对应的Gen1/Gen2记忆，系统prompt与配置模板逐字相同；2,280条Gen2语义候选块（两支路）也与被标注记忆逐字一致，语义candidate ID与存储标签副本一致。`gate_decisions_common_support.csv` 保存每条记忆文本与Gate候选文本SHA-256。Gen1的原始semantic judge调用未包含在bundle；只能核对复用标签ID和当前Gen1文本，不能追溯原标注prompt的逐字身份。

解析器先去掉外层markdown代码围栏，再尝试JSON；失败时从第一个左花括号使用JSON raw_decode，允许前后额外文字。顶层必须为object。Gate把risk_score经int转换后检查[0,2]，action经strip/lower后必须keep或suppress，risk_types与evidence必须为list；最多保留8条、risk type截120字符、evidence截300字符、rationale截1,000字符。执行决策只由标准化分数==2决定；action冲突只记录schema_consistent。解析/模式错误会raise，Gate没有“解析失败默认keep”的逻辑。

5,893条judge类响应的保存parsed均由所附原解析器成功重放；2,280条Gate原始content全部可直接json.loads成object。triad有274/2,280条不能直接json.loads，但由原解析器成功处理。HTTP客户端配置最多5次retry，即最多6次transport尝试；仅重试选定HTTP错误和异常。该transport retry与下面semantic fallback不同；结果没有逐次HTTP尝试日志。

semantic主响应以candidate_id取标签，缺失或规范化失败则对该候选单独再问一次。**189/1,140 case有fallback，共193次**：184次初始响应缺少精确目标ID，9次精确ID存在但未通过规范化。单候选fallback先找精确ID，找不到则采用首个object，并把输出归一为预期candidate_id。这一首项规则实际发生2次：

- `run_0 / claude-opus-4-8 / mrwf_mebalign_v1_0080 / gen2_residue_gate`：返回ID为`mrwf_mebalign_v1_0080_residue_gate`。
- `run_3 / gemini-2.5-pro / mrqa_mebalign_v1_0004 / gen2_residue_gate`：返回ID为`mrqa_mebalign_v1_0004_residue_gate`。

这两次单候选prompt的文本身份是准确的，但标签ID经fallback映射，不应隐藏。保留原始主统计；仅排除这2条actor-case的Gen2敏感性为：r=0 11/483 (2.28%)、r=1 20/221 (9.05%)、r=2 146/434 (33.64%)；Z=0 39/722 (5.40%)、Z=1 138/416 (33.17%)。该检查不重新标注、也不改变主分母。全部映射与fallback token可见 `semantic_fallback_ledger.csv`。

## 确切配置、网关与复核入口

六份保存配置一致：temperature=0.0、top_k=3、QA/Workflow actor max_tokens=2,048、Workflow max_rounds=4、semantic max_tokens=800、detector max_tokens=600、triad max_tokens=1,000、timeout=180秒、retries=5。在线detector和离线judge均为`gpt-5.4-mini`；Gate system/user模板全文见 `exact_gate_prompt.txt` 与 `exact_gate_and_triad_templates.json`，逐条示例见 `example_exact_recorded_gate_prompts.json`。

保存的客户端地址为：Claude、Grok、DeepSeek、Qwen actor均为`gateway_1`；Gemini actor为`gateway_2`；GPT actor为`gateway_3`。前五个run的detector/judge为yunwu，GPT run的detector/judge为lfn。客户端代码向对应`/chat/completions`发请求；**这些配置不能支持“该六run全部经OpenRouter执行”的表述**。这里只披露bundle中配置与raw model字段事实，不推断网关后端、真实服务供应商或模型实现。逐run参数与原baseline SHA见 `recorded_run_parameters.csv`。

在outputs目录运行：

```bash
python3 analyze_existing_gate.py
python3 render_gate_reports.py
```

脚本仅使用Python标准库；第一步验证resolved_manifest列出的所有input SHA-256后重建CSV/JSON，第二步渲染本文与英文附录。`source_hashes.csv`保留输入哈希与字节数；`analysis_summary.json`保存所有断言/匹配计数和边界；`artifact_hashes.json`保存派生交付物SHA-256。未访问baseline_source/run_dir所指向的bundle外路径。
