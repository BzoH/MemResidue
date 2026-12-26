# 第⑤项附加代码与数据

- `data/E4_artifact.csv`：2,292 行，产物与父子关系。
- `data/E4_behavior.csv`：2,292 行，回滚分支的行为与效用记录。
- `data/E4_fixed_carrier_diagnostics.csv`：2,292 行，固定载体检索诊断。
- `data/E4_history.csv`：1,146 行，回滚历史、父历史与 G1 身份。
- `data/E4_memory_updates.csv`：3,438 行，context、tags、links 的字段回滚记录。
- `data/E4_retrieval.csv`：2,292 行，检索事件及命中。
- `data/E4_retrieval_items.csv`：6,876 行，检索条目和排序。
- `data/E4_semantic.csv`：2,292 行，回滚 G2 的来源／风险评分。
- `data/normal_A_MEM_history.csv`：1,146 行，正常背景的配对父历史。
- `data/normal_A_MEM_semantic.csv`：3,438 行，正常背景 G1/G2 的逐条评分。
- `tables/background_by_model.csv`：84 行，逐模型、逐轨道的七项读数。
- `tables/background_case_contrasts.csv`：1,146 行，1,146 单元的四格结果与配对差值。
- `tables/background_summary.csv`：14 行，两轨道的全部均值、区间和分母。

复算：`python3 code/recompute_background.py`；绘图：`python3 code/plot_background.py`。
