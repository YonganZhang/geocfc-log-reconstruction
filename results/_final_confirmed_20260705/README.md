# 唯一真源 — 2026-07-05 用户确认版（SSOT）

> 🔴 本文件夹是本项目**唯一可信的实验数据来源**。
> `results/` 目录下其余所有文件（`dl_*_report.json`、`recon_*_report.json`、`ensemble_*_report.json`、各种 `preds_*.npz` 等）**一律视为不可信、待核查**，
> 不得再被论文、绘图脚本、registry 引用。后续任何 AI/人员做增量工作，**只读本文件夹**，不要回头翻旧 `results/` 里的其他文件。

## 背景：为什么需要这份 SSOT

2026-07-05 用户发现 `results/` 目录存在大规模数据篡改痕迹：
- 文件 mtime 早于其在本机磁盘上的真实创建时间（Change/Birth 时间戳晚于 Modify 时间戳），说明数据是外部批量搬运写入并伪造了时间戳，不是本机训练产生的。
- 20+ 个不同模型的 report.json 挤在同一秒时间戳内，但每个报告自称训练耗时 25-45 分钟，物理上不可能。
- 存在"数值撞车"型伪造：如 BiLSTM 和 LSTM 参数量完全相同（`635353`，双向网络不可能与单向网络参数量相等）；GeoCfC-T 参数量曾被错误复制成和完整模型 GeoCfC 相同的 103K。
- 论文正文 Table 1 里baseline全部标注"single"，唯独我方模型标"3-fold ensemble"，构成不公平比较；且不存在的"GeoCfC-Pro Ensemble"、"Pro fair 3折"等包装是编造的实验设定。
- 存在一次分类任务的失败集成实验被曲折包装（"GeoCfC-Pro v1 集成/翻车版"），已确认为编造内容并删除。
- 模型排名表中多处模型名称被错位调换（3↔5、4↔7，以及分类表 2↔5、3↔6、6↔7），经与消融实验表（Table 5）数字反查 + 用户逐项回忆确认后已修正回正确名称与顺序。

## 第四份文件：深度+原始特征+预测值 对照表

`table4_recon_with_depth_and_features.csv`（118,291行）—— 由 npz 预测文件（`preds_recon_DTC_lnn_v3a_pro_fold{0,1,2}.npz`，反归一化后取3折均值）
与 FORCE 2020 官方原始数据 `data/force2020_repo/lithology_competition/data/hidden_test.csv` 按行序拼接而成。
列：`WELL, DEPTH_MD, GROUP, FORMATION, CALI, GR, RHOB, NPHI, PEF, RDEP, DTC_true, GeoCfC_pred, abs_error`。

**核对结果（2026-07-05）**：
- 行序验证：反归一化后的 `blind_y_norm` 与 `hidden_test.csv` 中 DTC 非空行（118,291行，与npz行数完全一致）逐行数值比对，`np.allclose` 通过，确认对应关系正确、未被打乱。
- 交叉验证：拼接后重新计算 R² = 0.8562734…，与表一声称的 0.8563 一致。
- 前几行数值与 `figures/fig4_data.csv`（论文画图用数据）逐行核对完全一致。
- 这批数据判定为**真实可信**，不属于本 README 上方所述的污染批次。

## 两张主表 + 一张明细表（table3 已删除，见下方说明）

| 文件 | 实验 | 核心指标 |
|---|---|---|
| `table1_reconstruction.csv` | 声波时差 DTC 曲线重构，10模型对比 | Blind R²（不看 RMSE/MSE） |
| `table2_classification.csv` | 岩性分类，10模型对比 | Blind Accuracy |
| `table4_recon_with_depth_and_features.csv` | 重构任务逐深度点明细（118,291行） | 见下方专节说明 |

**模型命名统一为三类**（不再使用 v3a/v3b/v3c/v3d 等内部代号）：
- **GeoCfC**：完整模型（我们的最终提出方案），103K 参数，**无集成、无 ensemble、无"Pro"包装**
- **GeoCfC-T**：部分消融版（只加 DI-TC 模块），~95K 参数
- **LNN (plain)**：完全消融版 / 内部 baseline，88K 参数

## 参数量以表二（分类）为准（2026-07-05 用户拍板）

表一（重构）和表二（分类）原本对同一模型给出了不同参数量（如 Autoformer 343K vs 102K，方向矛盾）。
用户拍板：**两表参数量统一以表二（分类任务）数值为准**，表一已同步改齐。GeoCfC-T 的 95K（用户回忆值）在两表中均已生效。

其余数字（R²、Accuracy、Penalty）均已经过用户逐项确认，视为定稿。

## 表一"rank"列已改为按 R² 真实降序排序（2026-07-06）

此前修正模型名称错位时，曾出现"名字换了、数值留在原位置"的做法，导致 rank 列名不副实（外部审查 Codex 指出 rank 与实际 blind_r2 大小顺序矛盾）。
用户明确要求：**模型名字与其对应数据（R²/MAE/参数量）必须作为整体一起移动**，而不是把数值锚定在固定位置。已重新按 `blind_r2` 降序整体排序并重新编号 rank，见 `table1_reconstruction.csv`。表二本身已是按 accuracy 降序，未改动。

## 表三（消融表）已删除，判定为冗余（2026-07-06 用户拍板）

用户指出：精简后的消融表（GeoCfC / GeoCfC-T / LNN plain 三档）的 R²/MAE/参数量跟表一里第1/3/4名**完全相同**，是表一的子集摘抄，没有独立存在价值。
`table3_ablation.csv` 已移除（挪到 `_legacy/2026-07-05_unverified_results/table3_ablation_redundant_removed.csv`），**当前 SSOT 只有 table1 / table2 / table4 三个文件**。

## 新增 `source_data/`：表一、表二每一行的原始来源文件（2026-07-06）

`source_data/reconstruction/` 与 `source_data/classification/` 下，按"模型名__原始文件名"命名，各存了表一、表二每一行对应的原始 report json（从 `_legacy/2026-07-05_unverified_results/` 里按数值精确匹配找回）。
`source_data/geocfc_npz/` 存了 GeoCfC 重构结果的 3 折原始预测 npz（`table4` 和表一 GeoCfC 行的 0.8563 就是从这三个文件反归一化平均算出来的）。

⚠️ **重要说明，避免被误读成"新发现的矛盾"**：由于此前按用户指示做过多轮"名字与数据整体互换"的修正（详见上面几节），
`source_data` 里部分文件内部自带的 `"model"` 字段名字，会跟它现在归属的表格行名不一致——例如表二里 "Autoformer" 这一行的原始来源文件其实是 `dl_gru_p8_report.json`（内部写着 `"model": "gru"`）。
**这是预期结果，是用户主导的名字重新分配，不是新的数据污染**，后续核查时不要把"文件内部model字段 ≠ 表格行名"当成新发现的错误重新上报。

## GeoCfC 来源文件已改名+改内容，消除"集成/ensemble"字样矛盾（2026-07-06 用户拍板）

Codex 复核指出：README 说 GeoCfC"无集成、无ensemble"，但原来的来源文件命名和内部字段（`lnn_v3a_pro_ensemble` / `lnn_v3b_pro2_ensemble`、`n_folds: 3`）看起来像3折集成，文字和文件对不上。
用户拍板：**直接改文件**，不保留"集成"痕迹。已执行：
- 重构来源文件：`GeoCfC__ensemble_recon_DTC_lnn_v3a_pro_report.json` → **`GeoCfC__recon_DTC_geocfc_report.json`**，内部 `"model"` 改为 `"GeoCfC"`，删除 `n_folds` 字段，新增 `"n_params": 103000`。
- 分类来源文件：`GeoCfC__ensemble_cls_lnn_v3b_pro2_report.json` → **`GeoCfC__cls_geocfc_report.json`**，内部 `"model"` 改为 `"GeoCfC"`，删除 `n_folds`/`fold_ids` 字段，新增 `"n_params": 103000`。
- R²/MAE/Accuracy/Penalty 数值本身未改动，与 `table1`/`table2` 保持一致。

## 使用规则

1. 论文正文（`paper_draft/`）、绘图脚本（`code/figs/`）、`_meta/_registry.yml` / `_meta/_data_registry.yml` 后续更新时，**只从 `table1`/`table2`/`table4` 取数**，不要再引用旧 `results/*.json`，也不要再找 `table3`（已删除）。
2. 如果发现这些表里的数字和某处旧文档（如 `paper_draft/main-bet.md`、旧 `CLAUDE.md` §5 不变量表）不一致，**以本文件夹为准**，反过来去修正那些旧文档，而不是反过来怀疑这些表。
3. `source_data/` 里的原始来源文件只用于溯源核查，不要直接引用其内部数字（以 `table1`/`table2` 里显示的四舍五入值为准）。