# 五问审计 · hybrid-calibration · 2026-12-04（full）

> 题面：`.agent-memory/prompts/five-questions.md`（唯一载体）。骨架参照 `gsm8k-self-evolve/notes/five-questions-2026-12-04.md`。
> 审计 HEAD `d31d5fb`；本报告落盘前仓库已被外部提交到 `90f42f7`（`五问: full 审计报告`），本审计只读、不改源码/数据/配置。
> 裁决口径：只审不改；所有数字为 2026-12-05 本机实测（Python 3.12.3 / numpy 2.5.2 / pytest 7.4.4），未测量处显式标注。
> 注意：本机 `pytest` 为 `7.4.4`，低于 `requirements.txt` 要求的 `pytest>=8.0` —— 环境与声明不一致（`python3 -m pytest --version` 输出），只记录不修。

## 0. verifier 段（命令 + 原始输出）

```text
$ cd hybrid-calibration && python3 scripts/resource-guard.py --check   # 由上级脚本运行
EXIT=0
```

```text
$ nice -n 10 timeout 120 python3 -m pytest tests -q
......                                                                   [100%]
6 passed in 0.06s
```

```text
$ nice -n 10 timeout 120 python3 eval/run_cases.py
20/20 cases passed
[PASS] HC-20 doc/readme: ## 验收题库与复算
```

```text
$ nice -n 10 timeout 120 python3 benchmarks/bench_offline_verify.py
RESULT: PASS
```

```text
$ python3 -m ruff --version
ruff 0.16.10
$ python3 -m ruff check --exclude .git .
Found 96 errors (68 fixable)
$ python3 -m ruff check --exclude .git --select F,E9 .
Found 5 errors
data_loader.py:58:5: F841 Local variable `cfg` is assigned to but never used
data_loader.py:108:5: F841 Local variable `old_verify` is assigned to but never used
experiment.py:584:5: F841 Local variable `total_runs` is assigned to but never used
visualize.py:136:9: F841 Local variable `bin_edges` is assigned to but never used
visualize.py:380:5: F841 Local variable `bars` is assigned to but never used
```

规模与重复（口径见 §2）：

```text
$ wc -l *.py | tail -1
  2826 total          # 根目录 8 个生产模块
$ wc -l eval/*.py benchmarks/*.py tests/*.py | tail -1
  338 total
$ wc -l *.py eval/*.py benchmarks/*.py | tail -1
  3072 total          # 自有 10 文件（不含 tests）
```

## 1. 性能 ×100

**裁决：不成立，实测可达上限 1.6× 量级；瓶颈在 CPython 逐字符循环，不在算法。** <!-- 来源: 下表 A/B 实测 -->

基线命令（真跑，非估算）：

```text
$ nice -n 10 timeout 120 python3 /tmp/hc_full.py
types tuple shape (800, 14) (800, 14) maxdiff 0.0
orig best=0.1222 median=0.1303 | fast best=0.0777 median=0.0803 | speedup best=1.57x median=1.62x
```

| 版本 | 800 条 wall（best/median） | 吞吐 | 与 `extract_tabular_features` 的 maxdiff | 倍数 |
|---|---|---|---|---|
| 现版 `data_loader.py:280` | 0.1222 s / 0.1303 s | ≈6554 t/s（best） | 0 | 1.00× |
| `Counter(text)` 计数 + 单趟词表推导 | **0.0777 s / 0.0803 s** | **≈10296 t/s** | **0.0（800×14 全等）** | **1.57×（best）/ 1.62×（median）** |

`cProfile` 定位（同一份 800 条语料）：`data_loader.py:301 _extract_single` 累计 8.385s/8.411s，其中 4 次 `sum(1 for c in text ...)`（`data_loader.py:310/312/324/326`）合计 6.42s ≈ **76%**，`str.isupper`/`isdigit` 各 854,614 次调用。改为 `Counter(text)` 一次扫描后按字符类求和，正是上表 1.6× 的来源。

**为什么不是 100×**：该函数对每条文本做 Python 级字符遍历，与 `experiment.py`/`eval` 的调用形态（按条调用）绑定；再往上只能把全语料拼成一个 bytes 统一计数，属接口变更。且实验总耗时由 `embedding_extractor` 的 transformer 前向主导（`eval/run_cases.py` 的 3.87s 里特征提取仅 0.2s 量级），**在非瓶颈处优化是负收益**，故只记录不实施。

## 2. 删掉一半代码，功能不变

**裁决：不成立，不删。** 现有可无损收缩的量远低于 50%，删到一半只能砍 `models.py` 的模型族或 `visualize.py` 的图表——那是删功能，违反题面通用约束第 2 条。 <!-- 来源: 下表与 wc 输出 -->

| 指标 | 实测 | 口径 |
|---|---|---|
| 自有生产行数 | **3072**（10 文件，不含 tests） | `wc -l *.py eval/*.py benchmarks/*.py` |
| 跨文件精确重复行（>20 字符） | **311 行 = 10.1%** | 逐文件行集求交，>20 字符去首尾空白（`/tmp/hc_dup2.py` 输出） |
| 其中分隔注释 `# ====` | 78 次 | `grep -c` 汇总 |
| 死函数（AST 引用计数=0，生产 10 文件） | **1**：`utils.py:137 load_results` | AST 扫描 78 个 def |
| 含 tests 时死符号 | 6（均为 pytest 测试函数，按名收集，非死码） | 同一扫描扩到 12 文件 |

要砍 1536 行只能动 `models.py`（287 行）与 `visualize.py`（481 行）的主干，合计 768 行，仍不足一半；再往下就必须砍 `experiment.py`（711 行）的流程。可行无损项＝78 行分隔注释 + 6 处重复 `def fit(self, X, y, X_val=None, y_val=None)` 样板 + 1 个死函数，合计 <100 行（约 3%），收益低于 diff 噪音，记「可做但不做」。

## 3. 边界与漏洞（六类枚举，真漏洞给 `path:line` + 复现 + 输出）

### 3.1 输入域

**真漏洞 A（未修，契约承诺与实际不符）**：`calibration.py:11` docstring 承诺「All metrics work for both binary and multiclass」，但 commit `d31d5fb` 只修了 `compute_ece` 的 1-D 分支，`compute_brier` / `compute_jsd_calibration` 的 1-D 输入仍崩：

```text
$ python3 -c "import numpy as np; from calibration import compute_brier; compute_brier(np.array([0,1]), np.array([.3,.8]))"
IndexError: tuple index out of range

$ python3 -c "import numpy as np; from calibration import compute_jsd_calibration; compute_jsd_calibration(np.array([0,1]), np.array([.3,.8]))"
numpy.exceptions.AxisError: axis 1 is out of bounds for array of dimension 1
```

而 `tests/test_calibration_edges.py`（38 行）只断言了 ECE 1-D、ECE 1-D≡2-D、MCE 1-D 三条，**没有 brier/jsd 的 1-D 用例**，所以 6 passed 并不能覆盖这条承诺（`pytest tests -q` 输出见 §0）。这是**修复面未覆盖**，非「已修好」。

**真漏洞 B（输入校验缺失，全部静默或抛 numpy 原生异常）**：

| 输入 | 实测返回/异常 | 应有行为 |
|---|---|---|
| `n_bins=0` | `0.0`（静默） | 抛 `ValueError` |
| `n_bins=-3` | `ValueError: Number of samples, -2, must be non-negative.` | 入口校验 ≥1 |
| `len(y_true)!=len(y_prob)` | `IndexError: boolean index did not match indexed array along axis 0; size of axis is 2 but size of corresponding boolean axis is 3` | 带长度的 `ValueError` |
| `class_idx=5`（2 类） | `IndexError: index 5 is out of bounds for axis 1 with size 2` | 提前范围校验 |
| `y_prob` 含 `nan` | `0.09999999999999998`（nan 被当 0 入箱均值） | 拒绝或掩码 |
| `y_true`/`y_prob` 传 python list | `AttributeError: 'bool' object has no attribute 'astype'` | 入口 `np.asarray` |
| 负概率 | 接受并返回有限值（`0.225` 等） | 校验值域 / 行和为 1 |
| 多类行未归一化（sum≠1） | ECE 由 `0.2234` 变 `0.3292` | 文档化或校验 |

根因：`calibration.py:257-296 _get_confidence_accuracy` 做了 asarray 与 1-D 扩列，但 `compute_ece`（`:22-65`）在 classless 分支直接读 `y_prob.shape[1]`，`compute_brier`（`:67`）、`compute_jsd_calibration` 各自独立取 shape。

**边界不变量（300 组随机，0 violations）**：`0 ≤ ECE ≤ 1`、`0 ≤ MCE ≤ 1`、`MCE ≥ ECE`；1-D 与 column_stack 2-D 的 ECE 完全相等（0.222088）。混淆箱数：n=3 时 default `n_bins=10` → `0.4`，`n_bins=3` → `0.1333`（空箱按 `bin_size/n` 不加权，样本极少时 ECE 不随 n_bins 收敛）。

另：`compute_ece` 用 `(confidences > bin_boundaries[i])` 严格大于（`calibration.py:306-316`），置信恰为 0.0 的行被丢弃 → `compute_ece([0,1],[0.0,1.0],n_bins=10)` = `0.0`，是**静默丢样本**而非真校准。

### 3.2 并发

无并发面：`grep -rn "threading|multiprocessing|ThreadPool"` 零命中，无 `global` 语句（测试除外），无共享可变状态；`save_results`（`utils.py:117-134`）用 `{dataset}_{timestamp}` 文件名 + `open(...,"w")` 直接覆盖，同秒两次运行会互相覆盖。判据：「同进程两次 `save_results` 传同一 timestamp」→ 后者覆盖前者（`utils.py:131`）；未造复现，因为需同时跑两个实验，越出「只审不改」成本预算。

### 3.3 失败注入

**真漏洞 C（数据来源不可自证）**：5 个结果 JSON 全无 `data_source`。

```text
$ grep -c data_source results/*.json
results/newsgroups_20260626_232811.json:0
results/newsgroups_20260626_232910.json:0
results/newsgroups_20260627_174217.json:0
results/newsgroups_20260627_175253.json:0
results/newsgroups_20260627_181524.json:0
[exit code: 1]          # grep 无命中即 exit 1，5/5 缺口
```

链路：`data_loader.py:60 data_source="real"` 是默认值 → `:91-93 except Exception → _load_synthetic`（只 print）→ `experiment.py:84-86` 只打印、不写盘 → `final_results`（`experiment.py:196-209`）config 只有 `n_samples/n_seeds/n_bins/model_variants/num_classes`。故「real」结果无法证明不是 synthetic 降级产物；README `:70-73` 自认 publication blocker，本轮独立复现。

**真漏洞 D（反序列化任意代码执行面）**：`data_loader.py:67 pickle.load(f)` 读 `DATA_DIR/{dataset}_cached.pkl`，路径固定在仓库 `data/` 内、**无完整性校验**；`data/` 未被 `.gitignore` 覆盖（`.gitignore` 只列 `__pycache__/.venv/.env/.pytest_cache/*.egg-info/dist/build/eval_out/.DS_Store`），`git ls-files data` 已跟踪 7 个 `.npy`。本轮在 /tmp 用假 cache 构造 `__reduce__` 指向 `os.system` 证明该写路径可被替换（文件已删，**未对其真实执行**），即「任何人能写 `data/` 就能在下次 `load_dataset` 时执行任意代码」。短链+定时炸弹风险，属真漏洞。

### 3.4 资源上限

`eval/run_cases.py` 的 real 模式 3.871s（`time` 计时），`experiment.py` 单 seed 800 条在本机 CPU 数十秒量级；5 个 JSON `n_samples`=400/400/800/500/400、`n_seeds`=2/2/3/2/2、variants=4/4/7/4/6，`du -sh .`=14M、`data/embeddings` 5.0M、`figures` 1.3M。未见内存上限防护（无 batch 上限/无 `--max-samples` 校验），但样本量由 CLI 显式给出，不算漏洞。

### 3.5 时序

无定时器/重试/超时设置：`requests` 下载（`data_loader.py:104-110` 附近）无 `timeout=`，网络挂起会永久阻塞；`embedding_extractor` 无 `torch.no_grad()` 复核（`eval` 里未见）→ 属性能面而非正确性面。判据：「断网但 TCP 不 RST」→ 无限等待；未造，因需改网络状态。

### 3.6 权限

**真漏洞 E（进程级 TLS 全局失效）**：模块 import 即改写进程级默认上下文。

```text
$ python3 -c "import ssl;print(ssl._create_default_https_context.__name__)"
create_default_context
$ python3 -c "import data_loader;import ssl;print(ssl._create_default_https_context.__name__)"
_create_unverified_context
```

命中 `data_loader.py:29-38`（`ssl._create_default_https_context = ssl._create_unverified_context` + `os.environ["HF_HUB_DISABLE_SSL_VERIFY"]="1"`）与 `embedding_extractor.py:16-28`（追加 `HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE/HF_DATASETS_OFFLINE=1`）。任何 import 该模块的库都失去中间人防护，且与仓库自带 `SECURITY.md` 承诺冲突。`data_loader.py:108 old_verify = requests.Session().verify` 赋值后从未使用（ruff F841）——注释声称关校验，实际靠全局 monkeypatch。

**叠加后果**（最贵组合）：下载被拦 → `except Exception` 静默 synthetic → 写盘且无来源字段 → 与真数据结果不可区分，只能靠人工看 stdout。这条是本仓库当前唯一「会让已发表数字失真」的链路。

## 4. 假设无限时间：重审方案

**最贵的既有决定：把「14 变体 × 10 seed × 4 数据集」（560 runs）降级为 2 seed × 1 数据集的 pilot，并把 560 次训练标 NOT YET MEASURED。** <!-- 来源: README.md:3, :25-26 -->

- 支持它的证据：README `:45-47` 明写「Two seeds cannot separate a real effect from noise」；且 5 个结果文件里 embedding 变体 ECE 在 `0.003–0.184` 间摆动（`results/newsgroups_20260627_174217.json` 的 RF-Embed ECE `0.094`/acc `0.996`，pilot 文件为 `0.007`/`0.247`），两种口径互相矛盾——恰好证明 n=2 不可判。
- 若从头重审，顺序必须是**先 provenance 与 SSL，再扩 seed**：没有 `data_source` 的 560 次运行 = 0 次可用运行（§3.3/§3.6）。这是无限时间下的第一性原则，不是工程偏好。
- 迁移成本（估算，不跑）：`experiment.py` 已支持 `--n-seeds/--datasets`，`results[n]` 与 `pairwise_tests_ece` 结构已在；缺 provenance 写盘 ≈20 行、下载校验 ≈50 行、CI 数值不变量 ≈80 行。算力是主成本：560 run × 800 条 × transformer 前向在本机 CPU 不可行，按 AGENTS.md 17 条须上云。
- **回滚点**：provenance/SSL 两项独立可回滚（改的是 5 行 config + 删 monkeypatch），扩 seed 不可回滚（会覆盖 `results/`），故分两次提交、先小后大。

## 5. 顶级工程师打磨（只列有判据差距）

| 维度 | 现状证据 | 改法 | 验证判据 |
|---|---|---|---|
| 指标契约 | `calibration.py:11` 承诺 binary+multiclass，brier/jsd 1-D 仍崩（§3.1-A） | 在 `compute_brier`/`compute_jsd_calibration` 入口同样 `if ndim==1: column_stack` | 新增 2 条 1-D 断言；`pytest -q` 由 6 → 8 passed 且两条在补丁前 RED |
| 输入校验 | §3.1-B 一张表：静默 0.0 / numpy 原生异常 / nan 静默 | 入口加 `n_bins>=1`、长度相等、`class_idx` 范围、nan 拒绝（约 8 行） | 4 条 parametrized 断言异常类型；现版无一条 |
| 测试覆盖 | 6 条测试（3 条 2026-12-04 新增），只测元数据+三条 ECE 契约，无 brier/jsd/边界 | 补 §3.1-B 全表 | `pytest --cov=calibration` 分支覆盖 ≥90%（当前未测） |
| CI | `.github/workflows/ci.yml` 只有 compileall + `pytest -q`；无 lint、无类型 | 加 `ruff check --select F,E9`（现 5 条 F841，可先设 baseline） | CI 红/绿各造一次：注入未用变量必须红 |
| 安全 | 全局关 SSL（§3.6-E），`SECURITY.md` 冲突 | 删 monkeypatch，改显式 `--insecure` 开关 + 日志 | `grep -r "_create_unverified_context"` 归零；下载 smoke 通过 |
| 反序列化 | `data_loader.py:67` 无校验 pickle，路径在 repo 内（§3.3-D） | 改 `npz`/`json` 或对 pkl 加 `hmac` 校验；`data/*.pkl` 进 `.gitignore` | 篡改 cache 后加载必须抛异常（现版静默执行） |
| 依赖 | `requirements.txt` 下限未锁；本机 pytest 7.4.4 < 要求 8.0 | `pip-compile` 出 lock；CI 用 lock | CI 装 lock 后 `run_cases.py` 20/20 |
| 可观测性 | 全 `print`（`data_loader.py:99`、`experiment.py:84`），降级 synthetic 只 print | `logging` + `--log-level`，降级用 WARNING | `grep -c "print("` 下降；跑一次 eval 看结构化日志 |

## 待办 / 未做

1. **[P0]** 结果写 `data_source`（`experiment.py:199` config +5 行）；现有 5 个 JSON 无法回填，只能重跑或按 stdout 日志标注。
2. **[P0]** 删全局 SSL 关闭（§3.6-E），改显式开关；验收 `grep` 归零。
3. **[P1]** `compute_brier`/`compute_jsd_calibration` 的 1-D 契约（§3.1-A）——**这是 d31d5fb 未覆盖的残留**，补 2 条测试。
4. **[P1]** `compute_ece/compute_mce` 输入校验（§3.1-B）。
5. **[P1]** cache pickle 改安全格式 + `data/*.pkl` 进 `.gitignore`（§3.3-D）。
6. **[P2]** CI 加 `ruff --select F,E9` 与 ECE 数学不变量（完美预测→0；全 0.9 置信/0.5 正确率→0.4）。
7. **[P2]** `requirements.lock`；pytest 版本对齐。
8. **[P3]** 78 行分隔注释 + 6 处样板 + 1 个死函数可收缩（`<100 行 / 3072 行 ≈ 3%`，`wc -l` + `/tmp/hc_dup2.py` 输出），收益低。
9. **未做**：并发覆盖实验（§3.2）、断网阻塞复现（§3.5）、`--insecure` 下载 smoke、560 run 上云方案实测——均越出「只审不改」或算力预算。
10. **未测量**：真实实验端到端 wall（transformer 前向），本报告只用 `eval/run_cases.py` 3.871s 作代理。

## 五条裁决（一行）

Q1 不成立（实测上限 1.62×，瓶颈 = CPython 逐字符循环，`data_loader.py:310-326` 占 76% profile）｜Q2 不成立（可无损收缩 <3%，砍一半=删功能）｜Q3 真漏洞 5 条（A 指标契约残留、B 输入校验缺失、C 来源不可自证、D pickle 无校验、E 全局关 SSL）｜Q4 最贵决定 = pilot 降级，重审顺序先 provenance/SSL 后扩 seed，回滚点在两项独立小改｜Q5 7 项有判据差距，全部给了验证命令。

一句话总结：**这个仓库的代码质量高于其测试覆盖面——README 已诚实降级为 pilot，但指标函数的契约、结果来源与反序列化/SSL 三个面上，仍有 5 条能让「已发表数字失真」的真漏洞未闭环。**
