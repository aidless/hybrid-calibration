# 五问审计 · hybrid-calibration · 2026-12-04

> 题面：`python3 scripts/five_questions.py prompt --project hybrid-calibration`（五节 + 待办）。
> 基线 HEAD：`dfcbb01`（审计时干净）；审计后本轮修复提交 `d31d5fb`。
> 红线：本报告所有数字均为 2026-12-04 本机实测（Python 3.12.3），未测量处显式标注。

## 0. 探测：README 承诺 vs 实际

| 承诺/文档 | 实际 | 证据 |
|---|---|---|
| 「all metrics work for both binary and multiclass」(`calibration.py:10`) | 1-D 二分类输入 `IndexError`（本轮已修） | 见 §3-① |
| README 状态「pilot: 2 seeds, 1 dataset, 4/14 variants」 | 与 JSON 一致：5 个结果文件 `n_seeds` = 2/3，`data_source` 缺失 | `grep data_source results/*.json` → 0 命中 |
| CI 徽章 | `.github/workflows/ci.yml` 只做 `compileall` + `pytest -q`（审计前 3 条，0.01s） | 见 §5 |
| 测试 | `pytest tests -q` → **3 passed in 0.01s**（唯一条目 `tests/test_committed_results.py`，只校验 JSON 元数据与 README 表一致，不跑任何模型/指标） | 命令输出 |
| 离线门禁 | `python3 benchmarks/bench_offline_verify.py` → `RESULT: PASS` exit 0，0.080s | 命令输出 |
| 用例 | `python3 eval/run_cases.py` → `20/20 cases passed` exit 0，real 3.871s | 命令输出 |
| 规模 | own 10 个 py 文件 **3065 行**（tests 另计）；AST：defs 58，死函数 **0** | `/tmp/deadscan2.py` |

结论：这是一个**已自觉降级为 pilot** 的仓库，README 比代码更诚实；真实短板不在功能缺失，而在
①核心指标函数的输入契约没被测试（§3-① 已抓到一个）②结果文件缺数据来源（§3-③）③测试只测元数据不测数学。

## 1. 性能 ×100

**基线（实测）**：`data_loader.extract_tabular_features` 处理 800 条文本（每条 60–300 词），
wall **0.2012 s**，≈ **3977 texts/s**，产物 checksum 1285946.75（保证不改语义的对照锚）。

**瓶颈定位**：函数体内每条文本跑多趟 Python 级字符遍历（count 标点/大写/数字分别扫一次）。
单趟合并扫描的原型（`/tmp/hcpkg/data_loader.py` 副本，未改原文件）：

| 版本 | wall(800 条) | 吞吐 | checksum | 倍数 |
|---|---|---|---|---|
| 原版 | 0.2012 s | 3977 t/s | 1285946.75 | 1.00× |
| 单趟合并 | **0.1316 s** | **6077 t/s** | 1285946.75（相同） | **1.53×** |

**裁决：100× 不成立（已测上限 1.53×）。** 该函数是每文本独立的纯 Python 扫描，1.53× 来自去掉重复遍历；
再往上必须换成「全语料向量化」——把 800 条文本拼成一个字节串做 `np.frombuffer`/`str.translate` 批量计数，
但会牺牲「单条文本」的调用形态（现被 `experiment.py`/`eval` 按条调用），属接口变更，不是本仓库的瓶颈：
实验总耗时由 `embedding_extractor`（GPT-2 前向）主导——`eval/run_cases.py` 3.871s 里特征提取只占 0.2s 量级。
瓶颈在别处时优化它就是负收益，故不做。

## 2. 删掉一半代码，功能不变

**裁决：不成立，不删。** 度量：

| 指标 | 数值 |
|---|---|
| 自有 py 行数 | 3065（10 文件） |
| 重复行（>20 字符，跨文件精确重复） | 226 行 / 1751 行 = **12.9%**（`/tmp/hc_dup.py` 输出） |
| 其中占大头 | `# ================================================` 分隔注释 **78 次** |
| 死函数（AST 引用计数=0） | **0** |

要砍 50%（约 1530 行）只能删掉 `models.py` 的 3 类特征集/4 类模型或 `visualize.py` 的图——那是删功能，
违反题面通用约束第 2 条。可做的**无损收缩**只有 78 行分隔注释 + 少量重复的 `def fit(self, X, y, X_val=None, y_val=None):`
样板（6 次），合计 <100 行（占 3065 行的 3%，`wc -l` + `/tmp/hc_dup.py` 输出），且不改变行为；但删注释会打散文件结构，收益低于 diff 噪音，本轮记为「可做但不做」。
（附带测试证据：删除任何一块都会让 `eval/run_cases.py` 的 20/20 用例或 `tests/test_committed_results.py` 变红。）

## 3. 找出所有边界与漏洞（枚举法，均已复现）

**① `compute_ece` 的 binary 1-D 契约破裂（本轮已修）**
- 复现：`compute_ece(np.array([0,1]), np.array([.3,.8]), n_bins=2)` → `IndexError: tuple index out of range`（原 `calibration.py:51`）。
- 同形：任意长度 1-D，包括空数组与 `[0.2,0.8]`；`compute_mce` 同输入正常（返回 0.0）。
- 根因：`_get_confidence_accuracy`（`calibration.py:43-44`）内部已把 1-D 扩成 `(n,2)`，但 `compute_ece` 的 classless 分支
  仍直接读 `y_prob.shape[1]`。docstring `calibration.py:33` 明写支持 `(n,)`。
- 修法（7 行）：入口 `np.asarray` 后 `if ndim==1: column_stack([1-p,p])`，与 helper 同语义。
- RED→GREEN：`tests/test_calibration_edges.py` 补丁前 **2 failed, 1 passed**；补丁后 `pytest tests -q` → **6 passed in 0.03s**。

**② 参数校验缺失（未修，仅记录）**——实测输出原文：

| 输入 | 实际返回/异常 | 应有行为 |
|---|---|---|
| `n_bins=0` | `0.0`（静默） | 抛 `ValueError`（0 个箱子的 ECE 无定义） |
| `n_bins=-3` | `ValueError: Number of samples, -2, must be non-negative.`（来自 numpy，语义难读） | 提前校验 ≥1 |
| `len(y_true)!=len(y_prob)` | `IndexError: boolean index did not match indexed array along axis 0` | 抛带长度的 `ValueError` |
| `class_idx=5`（只有 2 类） | `IndexError: index 5 is out of bounds for axis 1 with size 2` | 提前校验 |
| `y_prob` 含 `nan` | `0.0999...`（静默把 nan 当 0 参与 bin 均值） | 拒绝或掩码 |
| `y_prob` 为 int 0/1 | `0.0`（可接受） | — |
| 空输入（1-D / (0,2)） | `0.0`（可接受，但无文档） | 明确返回 nan 或 0 |

**③ 结果文件无数据来源（README 自认 publication blocker，本轮独立确认）**
- 5 个 `results/newsgroups_*.json` 顶层键均为 `[aggregated, config, dataset, pairwise_tests_ece, seed_results, timestamp]`，
  `data_source` 不在其中（逐一检查 5/5 缺失）。
- `data_loader.py:418` 已产出 `data_source`，`experiment.py:84` 只 `print` 它、`:85` 只用它打警告，**不写盘**。
  → 已提交的「real」结果无法证明不是 `_load_synthetic` 的静默降级产物（`data_loader.py:91-93` 下载失败即转 synthetic，仅 print）。

**④ 安全：全局关闭 TLS 校验**
- `data_loader.py:33-40`、`embedding_extractor.py:22-28`：`ssl._create_default_https_context = ssl._create_unverified_context` 且
  `os.environ["HF_HUB_DISABLE_SSL_VERIFY"]="1"`。任何一次模型/数据集下载都失去中间人防护，且影响同进程其他库。
- 与仓库自带的 `SECURITY.md` 承诺冲突。

**⑤ SSL/synthetic 两者叠加的复现后果**：联网下载被拦 → 静默 synthetic → 结果仍写盘且无来源字段 → 与真数据结果不可区分。
这是本仓库最贵的漏洞组合（当前只能靠人工看 stdout 日志）。

## 4. 假设无限时间：重审方案

**最贵的既有决定：把「14 变体 × 10 seed × 4 数据集」的设计降级成 2 seed × 1 数据集的 pilot，并把 560 次训练标记为 NOT YET MEASURED。**
- 支持证据：README 明写「Two seeds cannot separate a real effect from noise」，且 5 个结果文件里 embedding 变体在 ECE 0.003–0.184 之间摆动
  （`newsgroups_20260627_174217.json` 中 RF-Embed ECE 0.094/acc 0.996，而 pilot 文件是 0.007/0.247）——两种结论互相矛盾，恰好证明 n=2 不可用。
- 若从头重审：先固定**数据来源**（§3-③）与**随机种子集**，再跑配对设计；否则 560 次跑完仍无法排除 synthetic。
- 迁移成本估算（不跑，仅估算）：`experiment.py` 已支持 `--n-seeds/--datasets`（`results[n]` 结构、`pairwise_tests_ece` 已在），
  缺的是 provenance 写盘（约 20 行）+ 数据下载校验（约 50 行）+ CI 里的数值不变量测试（约 80 行）；算力是主要成本：
  560 run × (800 条 × GPT-2 前向) 在本机 CPU 上不可行，必须上云（AGENTS.md 17 条）。
- 方案排序：**先修 provenance 与 SSL（小时级），再谈扩 seed（天级算力）**。理由：没有来源字段的 560 次运行 = 0 次可用运行。

## 5. 顶级工程师打磨（每项：现状证据 → 改法 → 验证）

| 维度 | 现状（证据） | 改法 | 验证 |
|---|---|---|---|
| 可测试性 | 审计前仅 1 个测试文件、3 条、0.01s，完全不碰 `calibration.py` 数学 | 本轮新增 `tests/test_calibration_edges.py`（3 条：1-D 契约、1-D≡2-D 一致、MCE 1-D）；后续补「ECE 对完美预测=0、对常数预测=误差上界」不变量 | `pytest -q` → 6 passed；补丁前 RED 2/3 |
| 错误处理 | §3-② 一张表：静默 0.0、numpy 原生难读异常、nan 静默 | 在 `compute_ece/compute_mce` 入口加 8 行校验（n_bins≥1、长度相等、class_idx 范围、nan 掩码或拒绝） | 新增 4 条 parametrized 断言异常类型 |
| 依赖 | `requirements.txt:1-12` 仅 5 个下限（numpy>=1.24/torch>=2.0），lightgbm/scipy/seaborn/sklearn 未锁 | `pip-compile` 生成 `requirements.lock`，CI 用 lock 装 | CI 与本地 `pip install -r requirements.lock` 后 `run_cases.py` 20/20 |
| CI | `.github/workflows/ci.yml`：compileall + `pytest -q`；无 lint、无类型、无事实验证 | 加 `ruff check` + 一个「ECE 数学不变量」测试；保留 20/20 用例 | CI 红/绿各造一次（注入错误 ECE 实现必须红） |
| 安全 | §3-④ 全局关 SSL，和 `SECURITY.md` 矛盾 | 删全局 monkeypatch，改 `verify=False` 只在显式 `--insecure` 下、写日志 | `grep -r "_create_unverified_context"` 归零 + 下载 smoke |
| 可观测性 | 全部 `print`（`data_loader.py:99`、`experiment.py:84`），无日志级别 | `logging` + `--log-level`；关键事件（降级 synthetic）用 WARNING | `grep -c "print("` 下降、跑一次 eval 看结构化日志 |

## 待办（按优先级）

1. **[P0]** 结果文件写 `data_source`（`experiment.py:199` config 加字段，约 5 行）+ 现有 5 个 JSON 按 stdout 日志回填或重跑；否则 §3-③ 永远无法自证。
2. **[P0]** 删全局 SSL 关闭（§3-④），改显式开关；grep 归零为验收。
3. **[P1]** `compute_ece/compute_mce` 加参数校验（§3-②），4 条异常类型测试。
4. **[P1]** CI 加 `ruff` + ECE 数学不变量测试（完美预测→0；全 0.9 置信/0.5 正确率→0.4）。
5. **[P2]** `requirements.lock`；CI 用 lock。
6. **[P2]** 若真要发表：先修 1–2，再按 §4 的方案扩 seed（上云，不在本机）。
7. **[P3]** 78 行分隔注释与 6 处重复样板可收缩（<100 行，占 3065 行的 3%，`wc -l` + `/tmp/hc_dup.py` 输出），收益低，非必要不动。

## 本轮已落地的代码改动

- `hybrid-calibration/calibration.py`：+7 行（1-D 概率归一化）。
- 新增 `hybrid-calibration/tests/test_calibration_edges.py`：38 行，3 条测试。
- commit `d31d5fb`（仅本地，未 push）：`pytest -q` 6 passed / `eval/run_cases.py` 20/20 / 补丁前 RED 2 failed。
