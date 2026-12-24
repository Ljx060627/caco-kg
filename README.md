# CaCoKG：特征校准与对比检索增强的知识图谱多跳推理系统

[![CI](https://github.com/Ljx060627/caco-kg/actions/workflows/ci.yml/badge.svg)](https://github.com/Ljx060627/caco-kg/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/License-MIT-green)

> **一句话简介**：CaCoKG 是一个纯 Python / NumPy 实现的知识图谱多跳推理与低资源对比式检索增强（RAG）幻觉抑制系统，将“经典启发式搜索（A*/MCTS）+ 遗传算法权重优化 + 语义软引导”与“分歧感知门控、小样本特征校准、路径级四重事实校验与有界自修正”组成闭环，并提供 Flask 后端、原生 Web 前端与全离线可复现评测。

**重要离线声明**：本仓库全部正式实验均在参数完全公开的离线受控模拟器下执行（KG 使用 `SimulatedGuidance` 模拟链接噪声与语义幻觉；RAG 使用注入 `RAGPipeline` 的 `OfflineSimulatedLLMClient`），**未调用任何外部付费大模型 API，API 调用次数为 0、费用为 ¥0**。仓库保留的 `scripts/run_live_llm_experiments.py` 与 `--enable-live-llm` 仅为默认关闭的可选外部接口（`enable_live_llm=False` 时不会发起任何网络 LLM 请求）。

---

## 1. 项目名称与一句话简介

- **项目名**：`caco-kg`（Calibration-and-Contrastive KG Reasoning，特征校准与对比式检索增强的知识图谱多跳推理）。
- **定位**：面向“算法、数据、仿真与安全评测置于同一真实任务闭环”的方法型系统，覆盖知识表示与规则物化、混合启发式搜索、小样本校准、对比式检索增强、证据事实校验、Web 交互系统与持续集成全链路。
- **深入文档**：
  - 系统架构与模块边界：[`docs/architecture.md`](docs/architecture.md)
  - 完整实验记录、消融与 RAG 旁路分析：[`docs/experiments.md`](docs/experiments.md)
  - 数据来源、切分与许可证：[`data/README.md`](data/README.md)
  - 冻结发布版本：`v1.0.0`（[`releases/tag/v1.0.0`](https://github.com/Ljx060627/caco-kg/releases/tag/v1.0.0)，附干净代码包与不超过 1 分钟的 DEMO 演示视频，实测时长记录于 Release 页说明）

## 2. 问题定义、适用场景与主要功能

### 问题定义

在多跳知识图谱问答中，给定起点实体 $s$、桥接实体文本 $b$、目标跳数 $L$ 与答案类型 $\tau_A$，系统需输出终端答案实体（或在证据不足时输出 `UNKNOWN` 安全拒答）。真实闭环中存在两类相互耦合的干扰：

1. **上游实体/关系链接噪声**：实体链接器把桥接文本链到错误同名实体，使押注强锚点的搜索策略在错误子图上收敛；
2. **大模型式语义软引导幻觉**：外部语义打分对“看似相关但跳数错、关系不存在、终点类型错或桥名对不上”的路径给出高分，朴素线性软融合（如 `0.7*s_lin + 0.3*score_llm`）会直接放大幻觉。

### 适用场景与主要功能

- **学术知识图谱多跳推理**：基于 OpenAlex 构建的 6,828 实体 / 27,289 边属性图（10 类可遍历关系，另含 RDFS 物化逆边 9,228 条独立溯源），支持 T1–T10 十类多跳模板与 1,400 题防泄漏基准。
- **低资源多语言 RAG 对照旁路**：在中（zh）、泰（th）、越（vi）、阿（ar）四语言 XQuAD 平行问答与英文平行证据上检验“检索—过滤—校验—修订—拒答”证据链的多重约束边界，如实报告跨语言对齐与单语端到端指标的权衡。
- **交互式可视化对抗演示**：Flask REST 后端 + 原生 HTML/CSS/SVG/JS 前端（无需 Node/npm 构建），可交互调节链接噪声与模拟幻觉率、并排对比多方法结果、查看 SVG 证据链子图与校验日志。

## 3. 方法概述或简明架构图

```text
┌─────────────────────────── CaCoKG 离线建模层 ───────────────────────────┐
│ OpenAlex 抓取 → 类型化属性图 + RDFS 物化/规则前向链(独立 prov 溯源)        │
│ → 训练/验证/测试按起点实体切分(831/286/283, 零实体泄漏)                   │
│ → 九维可校验特征 f0..f8 → 鲁棒多条件 GA 学启发权重 w (仅训练/验证集)      │
│ → InfoNCE 双塔对比编码器(哈希特征 Wq,Wd) + 小样本收缩/温度校准适配器      │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌─────────────────────────── CaCoKG 在线推理闭环 ─────────────────────────┐
│ ① 先验增强 A*：s = (1-α)·s_lin + α·p_val, h=(L-d)(1-s), f=g+h           │
│    └─ 分歧门控：e=0.5·f5+0.5·f6, ω=exp(-β·max(0,|f7_raw-e|-0.25))       │
│ ② 候选池打分排序 → 候选路径四重事实一致性校验（跳数/边与类型/意图/桥名） │
│ ③ 首个通过者输出；全部失败则触发一轮有界自修正：                         │
│    丢弃可疑桥锚点ID + 降软引导权重(w[8]×0.5) + 升对比意图权重            │
│    + 门控变严(β×1.5) + 半预算二次 A* → 用同一严格校验器复检              │
│ ④ 复检仍不通过 → 安全拒答 UNKNOWN（绝不强行猜测）                       │
└─────────────────────────────────────────────────────────────────────────┘
```

**核心机制**：

- **九维特征与鲁棒 GA**：`f0` 类型匹配、`f1` 桥锚点掩码、`f2` 类型距离、`f3` 对数出度、`f4` 桥名 Dice、`f5` 对比意图余弦映射、`f6` 词法 Dice、`f7` 门控后语义分、`f8` 深度进度。鲁棒 GA 在干净与含噪验证条件下联合优化（最佳适应度 1.0917，学习轨迹 1.0582→1.0917），避免在干净验证集上过拟合单一强锚点权重。
- **四重路径校验与解耦裁判**：校验器 `check_kg_path` 不读取搜索内部打分与金标答案，只依据路径结构、本体 schema、`prov` 来源、对比意图与桥表面对齐独立裁决。KG 对比编码器 InfoNCE 损失由 5.2054 收敛至 4.2684（60 轮）。
- **低资源 RAG 三重约束迁移**：把 KG 的“路径校验—自修正—拒答”迁移为文本证据链校验 `check_text_support`（词元重叠/子串落地 + 语义相似度），并在修订分支注入幻觉告警提示与扩展上下文（前 `top_k+3` 篇）。

## 4. 环境要求与安装步骤

- **Python 版本**：>= 3.11（CI 在 Ubuntu Python 3.11 与 3.12 矩阵测试；本地正式实验使用 Windows 11 + Python 3.12.10）。
- **运行依赖**：仅 `numpy`、`Flask`、`requests`、`PyYAML`（全部经典启发式、InfoNCE 编码器、逻辑回归校准与跨度排序器均为**纯 NumPy 手写**，不依赖 PyTorch、scikit-learn 或 SciPy）。
- **开发/出图依赖**：`pytest`、`pytest-cov`、`ruff`（`.[dev]`），以及可选的 `matplotlib`（`.[exp]`，生成论文图与 CSV 表）。

```bash
# 1. 克隆仓库并进入根目录
git clone https://github.com/Ljx060627/caco-kg.git
cd caco-kg

# 2. 创建虚拟环境（可选但推荐）
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 3. 以可编辑方式安装核心库与开发依赖（生成图片需再加 .[exp]）
python -m pip install -e ".[dev]"
# 如需本地重新生成 Matplotlib 实验图：
# python -m pip install -e ".[dev,exp]"
```

## 5. 数据获取与目录放置

详细来源、下载日期、许可证与防泄漏切分见 [`data/README.md`](data/README.md)。摘要如下：

| 数据 | 许可证 | 放置目录 | 获取方式 |
| --- | --- | --- | --- |
| OpenAlex 学术文献与引文（CC0） | CC0 1.0 | `data/raw/openalex_page_*.json`（缓存）→ `data/processed/kg.json` | `python scripts/fetch_data.py --config configs/experiments.yaml` |
| XQuAD 多语言平行问答（`en, zh, th, vi, ar` 正式使用，`hi` 本地留存未用于正式评测） | CC BY-SA 4.0 | `data/raw/xquad/xquad.{en,zh,th,vi,ar,hi}.json` | 从 `https://github.com/deepmind/xquad` 下载后放入该目录 |

- KG 基准按**起点实体**分层切分：`train=831`、`val=286`、`test=283`（共 1400 题，`no_entity_leakage=True`）。
- XQuAD 离线 RAG 按**文章索引与 context 字符串**切分：`0..21` 仅用于训练（对比编码器、跨度排序器、闭卷记忆对、干扰词池与噪声段落），`22..27` 仅用于超参/阈值标定（`l2`、词法权重 `lw`、过滤分差 `filter_margin`、拒答阈值 `rev_min_score`），`28..47` 为**冻结测试集**（四语言共 1,860 题，所有标定完成后只正式评估一次）。脚本启动时断言三个切分的归一化 `context` 集合两两交集为空。
- `data/raw/` 与 `data/processed/` 均已加入 `.gitignore`，不会提交到仓库；仓库内 `results/` 只保留正式实验的**汇总 JSON、CSV 表、图与界面截图**供审查追溯。

## 6. 最小可运行示例

### 方式 A：5 行代码直接跑核心库（用合成小图，无需下载数据）

```python
from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.pipeline import CaCoKGConfig, CaCoKGPipeline

# 见 tests/unit/ 中的合成 KG 构造夹具；也可直接跑单元测试体验最小闭环：
# python -m pytest tests/unit/test_search_and_calib.py -q
```

最小命令行冒烟（自动在临时目录构造合成 KG 并执行搜索）：

```bash
python -m pytest tests/unit -q -k "search or factcheck or fewshot"
```

### 方式 B：使用已构建好的本地 KG 数据启动 Web 演示

若已按第 5 节生成 `data/processed/kg.json`、`data/processed/benchmark.json`（或你本地已有这两个文件与 `results/model_artifacts.npz`）：

```bash
python -m caco_kg.server.app --port 5055
# 浏览器访问 http://127.0.0.1:5055/
# 健康检查：curl http://127.0.0.1:5055/api/health
```

也可以直接用 Flask 测试客户端在本地无端口验证接口：

```bash
python -c "from caco_kg.server.app import create_app; app=create_app(); c=app.test_client(); print(c.get('/api/health').json)"
```

## 7. 训练、评估、演示命令

所有默认命令均为**纯离线受控模拟**，不发起外部 LLM 调用：

```bash
# (1) 抓取 OpenAlex 并构建 KG 与防泄漏多跳问答基准（需外网访问 api.openalex.org）
python scripts/fetch_data.py --config configs/experiments.yaml

# (2) 正式 KG 多跳推理评测（3 个种子 2026/2027/2028，输出到 results/）
# 若本地已有 model_artifacts.npz 且只想快速复跑搜索指标，可加 --reuse-artifacts（见 --help）
python scripts/run_experiments.py --config configs/experiments.yaml

# (3) 正式离线 XQuAD 四语言 RAG 评测（0..21 训练 / 22..27 标定 / 28..47 冻结测试一次评估）
# 建议先设置单线程 BLAS 环境变量以避免 OpenBLAS 线程争用导致矩阵计算变慢：
# Windows PowerShell: $env:OPENBLAS_NUM_THREADS="1"
# Linux/macOS: export OPENBLAS_NUM_THREADS=1
python scripts/run_offline_rag.py

# (4) 由 results/*.json 生成全部出版级 PNG 图（results/figures/）与 CSV 表（results/tables/）
python -m pip install -e ".[exp]"   # 首次需要 matplotlib
python scripts/make_figures.py

# (5) 启动交互演示系统（Flask 后端 + 原生前端）
python -m caco_kg.server.app --port 5055
```

可选外部 LLM 接口 `scripts/run_live_llm_experiments.py` **不在默认流程中调用**；只有显式配置密钥并通过 `--enable-live-llm` 开关启动时才会请求外部服务（本仓库正式实验从未开启）。

## 8. 测试和代码检查命令

与 GitHub Actions CI（`.github/workflows/ci.yml`）完全一致的门禁：

```bash
ruff check .
ruff format --check .
pytest -q --cov=caco_kg --cov-report=term-missing --cov-fail-under=70
```

- 当前单元与集成测试共 **60 项**，覆盖率高于 80%（高于 CI 的 70% 门禁）。
- 覆盖内容：KG 构建与 RDFS/规则溯源、A*/BFS/MCTS/GA 内核、九维启发式与分歧门控、小样本收缩/校准适配器、四重路径校验、CaCoKG 自修正、对比编码器多正例掩码契约、泰文组合记号 Unicode 保留、跨度排序器训练/推理一致性、`caco_full` 修订扩展上下文、Flask REST 路由与静态资源。

## 9. 主要结果与指标口径

### 9.1 KG 多跳推理正式结果（纯离线模拟，3 种子 `2026,2027,2028`）

评测协议：从测试集固定抽取 232 道题，3 个种子重复共 **n=696 配对观测/方法**；基准共 1400 题（T1–T10 各 140 题），平均金标集合大小 5.73，桥提及率 0.5307。KG 意图阈值 `min_intent_sim=-0.05` 由验证集 Youden's J 选定（正例均值 0.5324、负例均值 0.2606）。

**表：主压力条件（链接噪声 0.3 + 模拟幻觉率 0.35）总体对比**

| 方法 | Acc ↑ | HR ↓ | Abstain ↓ | SelectiveAcc ↑ | 集合 F1 ↑ | Ext |
| --- | --- | --- | --- | --- | --- | --- |
| CaCoKG (本文完整方法) (`caco_full`) | 0.9943 | 0.0029 | 0.0029 | 0.9971 | 0.6469 | 81.47 |
| GA-A*（GA 学启发权重） (`ga_astar`) | 0.9468 | 0.0417 | 0.0115 | 0.9579 | 0.6196 | 7.47 |
| GA-A* 候选池 (`ga_astar_pool`) | 0.9468 | 0.0417 | 0.0115 | 0.9580 | 0.6207 | 86.73 |
| 手工权重 A* (`hand_astar`) | 0.9296 | 0.0345 | 0.0359 | 0.9642 | 0.6122 | 10.93 |
| MCTS (UCT) (`mcts`) | 0.9138 | 0.0762 | 0.0100 | 0.9231 | 0.6022 | 91.14 |
| GA-A* + 朴素软引导 (`ga_astar_soft`) | 0.8678 | 0.0618 | 0.0704 | 0.9339 | 0.5720 | 19.89 |
| 朴素软融合 A* (`naive_fusion_astar`) | 0.8104 | 0.0704 | 0.1193 | 0.9205 | 0.5303 | 28.94 |
| ML 候选池（未校准） (`ml_astar_pool`) | 0.9971 | 0.0029 | 0.0000 | 0.9971 | 0.6490 | 81.22 |
| BFS 广度优先 (`bfs`) | 0.7069 | 0.1681 | 0.1250 | 0.8079 | 0.4961 | 35.40 |

- CaCoKG 相对 GA-A* 的配对 Acc 提升为 **0.0474**（95% bootstrap CI `[0.0316, 0.0647]`，p=0，n=696）；未校准 ML 候选池 `ml_astar_pool` 的 Acc 为 0.9971，与完整方法差异不显著（Δ=-0.0029），说明朴素堆叠高容量打分同样能在部分配置中给出高 Acc，**CaCoKG 的优势在于可解释的校准/门控与显式证据链校验闭环**。

**表：主压力条件消融**

| 配置 | Acc ↑ | HR ↓ | Abstain ↓ | SelectiveAcc ↑ |
| --- | --- | --- | --- | --- |
| 完整 CaCoKG | 0.9943 | 0.0029 | 0.0029 | 0.9971 |
| 去对比意图编码与校验 | 0.9325 | 0.0618 | 0.0057 | 0.9379 |
| 去校准适配器 | 0.9943 | 0.0029 | 0.0029 | 0.9971 |
| 去路径事实校验与自修正 | 0.9971 | 0.0029 | 0.0000 | 0.9971 |

**表：少样本支持集 K 下各策略 ECE（越低越好）**

| 支持集规模 | 支持集 BN (`support_bn`) | 样本协方差 (`sample_cov`) | 收缩校准 (`shrink`) | CaCoKG 完整门控 (`caco_full`) |
| --- | --- | --- | --- | --- |
| K=2 | 0.2587 | 0.3093 | 0.1439 | 0.1567 |
| K=4 | 0.2470 | 0.2332 | 0.1400 | 0.1368 |
| K=8 | 0.2912 | 0.2266 | 0.1516 | 0.1333 |
| K=16 | 0.2362 | 0.2373 | 0.1989 | 0.1430 |

- 压力曲线（链接噪声 0/0.2/0.4/0.7 下 GA-A* Acc 为 0.9480/0.9438/0.9438/0.9354，`ml_astar_pool` 为 1.0000/0.9979/0.9979/0.9959，CaCoKG 为 0.9979/0.9959/0.9959/0.9938）、预算曲线（预算 30/60/120/200 下 GA-A* 与 `ga_astar_pool` 结果及完整 Acc/Ext 曲线见 `budget_curve.json`）以及全部实验图与截图见 [`docs/experiments.md`](docs/experiments.md)。

**KG 指标口径红线（必读）**：

1. `Acc` 为非拒答且命中金标集合的比例；`HR` 为**非拒答且错误**的比例，必须与 `Abstain` 联合阅读（全拒答可得 HR=0 但 Acc 也为 0）。
2. `F1` 是预测实体集与平均大小约 5.73 的金标集合的集合 F1——单点输出一个正确实体时精确率 1、召回率约 1/5.73，因此 `Acc≈0.994` 与 `F1≈0.647` 并不矛盾。
3. `Ext` 口径因方法族而异：纯树搜索（`bfs`/`mcts`/`hand_astar`/`ga_astar`/`naive_fusion_astar`/`ga_astar_soft`）只计树节点扩展；候选池方法（`ga_astar_pool`/`ml_astar_pool`/`caco_*`）包含固定候选池内评估，故 CaCoKG 的 `Ext≈81.47` **高于**纯树 GA-A* 的 `7.47`。我们不声称 CaCoKG 扩展数最少，而是强调在相同候选预算内把路径选择正确率从 94.68% 提升到 99.43%。

### 9.2 离线 XQuAD 四语言 RAG 旁路结果（冻结测试集，每方法 1,860 题）

正式切分为 `0..21` 训练、`22..27` 标定、`28..47` 冻结测试（只评估一次）。阅读器为注入 `RAGPipeline` 的 `OfflineSimulatedLLMClient`，初稿以公开概率 `draft_fabrication_prob=0.32` 注入来自训练集干扰池的词项以模拟幻觉；金标答案**从不传给生成器或校验器**。修订拒答阈值 `rev_min_score=4.6877` 在验证集 22..27 上按 Chow 代价敏感拒识效用（答对 +1、错答 −0.5、拒答 0）标定。

**表：真实检索指标总体对比**（B1 在等长 L-only 池检索，B3/M1/M2 在双语+35% fit 噪声池检索；`P_hit@5` 为前 5 篇包含平行英文金标证据的比例）

| 系统 | HitRate@5 | Recall@5_set | Recall@20_set | MRR@10 | P_hit@5 | Noise@5 |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 0.7263 | 0.7263 | 0.8516 | 0.6340 | 0.0000 | 0.8547 |
| B3 | 0.9344 | 0.4753 | 0.4925 | 0.8847 | 0.0177 | 0.8099 |
| M1 | 0.1812 | 0.0957 | 0.1554 | 0.1650 | 0.0511 | 0.9617 |
| M2 | 0.1812 | 0.0957 | 0.1554 | 0.1650 | 0.0511 | 0.9617 |

**表：端到端生成与选择性回答指标总体对比**（`HR` 为非拒答且 F1<0.5 的比例）

| 系统 | F1 ↑ | EM ↑ | HR ↓ | Abstain | SelectiveF1 | 修订触发率 |
| --- | --- | --- | --- | --- | --- | --- |
| B0 (原生 LLM（闭卷受控模拟器）) | 0.0092 | 0.0000 | 0.6720 | 0.3274 | 0.0137 | 0.0000 |
| B1 (普通单语基础向量 RAG (L-only)) | 0.1018 | 0.0387 | 0.9140 | 0.0000 | 0.1018 | 0.0000 |
| B3 (冻结编码器双语 RAG) | 0.1278 | 0.0522 | 0.8903 | 0.0000 | 0.1278 | 0.0000 |
| M1 (微调双语对比编码器 RAG) | 0.0269 | 0.0065 | 0.9823 | 0.0000 | 0.0269 | 0.0000 |
| M2 (M1 + 对比式重排与质量过滤) | 0.0269 | 0.0065 | 0.9823 | 0.0000 | 0.0269 | 0.0000 |
| M3 (M2 + 事实一致性校验与一轮定向修正 (M3)) | 0.0302 | 0.0070 | 0.7242 | 0.2527 | 0.0405 | 0.2978 |

- RAG 显著性检验（2,000 次配对 bootstrap）：M3 vs M2 的 F1 差值 Δ=0.0033（95% CI `[0.0007, 0.0062]`）；端到端 F1 最高的系统为 **B3（0.1278）**。各语言细分、校验器工作点（幻觉初稿检出率、正确初稿误拦率）与跨语言命中/端到端风险的权衡讨论见 [`docs/experiments.md`](docs/experiments.md)。
- **与课堂小组报告的边界**：README 与 `docs/experiments.md` 中所有 CaCoKG KG 与 XQuAD RAG 表格均为**本仓库离线独立实测**；五次课堂小组报告的历史数字只作为研究动机引用，并在引用处明确标注“小组课堂报告数字，非本系统独立实测”。

## 10. 目录结构

```text
caco-kg/
├── pyproject.toml                 # 包元数据、依赖分组、Ruff/Pytest/Coverage 配置
├── README.md                      # 项目 12 节入口文档
├── LICENSE                        # MIT 代码许可证
├── CONTRIBUTING.md                # 分支、提交、测试与 PR 规范
├── SECURITY.md                    # 安全与密钥处理说明
├── .env.example                   # 可选外部接口环境变量名样例（无任何真实密钥）
├── configs/                       # YAML 超参数配置（default.yaml / experiments.yaml）
├── data/
│   └── README.md                  # 数据来源、下载日期、许可证与防泄漏切分说明
├── docs/
│   ├── architecture.md            # 模块架构、接口契约与数据流设计
│   └── experiments.md             # 完整实验协议、表格、图与可追溯结论
├── scripts/
│   ├── fetch_data.py              # OpenAlex 抓取、KG 构建与基准生成入口
│   ├── run_experiments.py         # KG 正式离线评测入口
│   ├── run_offline_rag.py         # XQuAD 离线 RAG 标定与冻结测试入口
│   ├── run_live_llm_experiments.py# 默认关闭的可选真实 LLM 外部接口（未用于正式结果）
│   └── make_figures.py            # 汇总 JSON -> PNG 图与 CSV 表
├── src/caco_kg/
│   ├── kg/                        # 属性图、OpenAlex 构建、链接与规则引擎
│   ├── search/                    # BFS/MCTS/A* 内核、九维启发式与遗传算法
│   ├── calib/                     # 小样本收缩 FMC/DAR/PAU 与逻辑回归价值模型
│   ├── contrastive/               # 纯 NumPy InfoNCE 双塔编码器、对比重排与事实校验
│   ├── llm/                       # 模拟语义引导器、预算护栏与可选 API 客户端
│   ├── rag/                       # 检索索引、RAGPipeline 与离线模拟阅读器
│   ├── qa/                        # 多跳问答模式、verbalizer 与防泄漏基准
│   ├── eval/                      # Acc/F1/ECE/检索指标与评测运行器
│   ├── pipeline.py                # CaCoKG 多方法统一推理、校验、自修正与拒答编排
│   └── server/                    # Flask 应用工厂与原生 HTML/CSS/JS 静态前端
├── tests/                         # unit/ 与 integration/ 自动化测试
└── results/                       # 正式实验汇总 JSON、tables/*.csv、figures/*.png、screenshots/
```

## 11. 团队分工与贡献说明

- 本开源仓库为**个人独立设计、编码与评测的实现**，公开仓库维护者为 GitHub 账号 **`@Ljx060627`**。仓库严格通过 Issue → 分支 → Pull Request → GitHub Actions CI → Squash Merge 的工程流程演进，贡献证据以公开 Issue、PR、提交记录和 CI 运行记录为准。
- **Issue 与模块贡献追溯**：
  - **Issue #1 → PR #4**（分支 `feat/issue-1-core-algorithms`）：知识图谱与规则物化、BFS/A*/MCTS/遗传算法、特征校准、对比编码器与路径事实校验、统一 CaCoKG 推理管线与单元测试。
  - **Issue #2 → PR #5**（分支 `feat/issue-2-server-ui`）：Flask REST API、原生 HTML/CSS/SVG/JS 三标签页交互前端、服务器集成测试与接口文档。
  - **Issue #3 → PR #6**（分支 `docs/issue-3-reproducibility-v1`）：离线 RAG 训练/标定/冻结测试严格隔离与多正例掩码修复、Unicode 组合记号归一化修复、正式实验结果汇总 JSON/CSV/图表、12 节 README 与架构/实验文档、`v1.0.0` 冻结发布。
- **课程小组课堂报告说明**：本方法的问题动机与早期观察参考了《人工智能》课程中 5 次课堂小组报告所讨论的递进问题（规则归结、A*/MCTS 与 GA 软引导、小样本校准、低资源 RAG）。课堂小组报告属于小组集体协作成果，其报告中出现的规模数字或实验数字在文档中一律标注为“小组课堂报告数字”，**不视为本仓库的独立实现成果，也不在本仓库重复分发小组报告原文**。

## 12. 已知限制、许可证、数据与第三方代码来源

### 已知限制（诚实披露）

1. **离线模拟器外推边界**：所有正式 KG 与 RAG 指标均在参数公开的离线受控模拟器下取得，未调用真实 DeepSeek 或其他商业 LLM API。模拟器按固定概率参数注入链接噪声、语义幻觉翻转与初稿跨度臆造，是对真实 LLM 失效模式的结构化近似，不能直接等同于闭源大模型的绝对表现。
2. **哈希表层对比编码器上限**：编码器基于词/字符哈希特征加线性投影，缺乏预训练深度多语句向量的跨语语义桥梁。在 RAG 旁路中可观察到“跨语平行英文证据命中 `P_hit@5` 上升、母语金标段落命中 `HitRate@5` 下降”的权衡现象，端到端 F1 不保证超越冻结编码器基线 `B3`——本文如实报告正、负收益。
3. **字面证据校验的语义盲区**：`check_text_support` 主要检验答案片段是否被检索证据字面/词元与语义支持，难以区分“字面出现在证据中但答非所问”的片段；严格复检也带来少量保守拒答（KG 去事实校验消融 Acc 0.9971 略高于完整方法 0.9943，相差约 0.28 个百分点，即约 2 题/种子的保守拒答代价）。
4. **数据规模**：OpenAlex 子图为 10 类可遍历关系的 6,828 实体教学级图谱；XQuAD 每语言仅取 48 篇平行文章按 22/6/20 篇切分，结论适用于受控评测尺度。

### 许可证与第三方来源

- **代码许可证**：MIT License（见根目录 `LICENSE`）。所有核心算法（图搜索、GA、InfoNCE 前向反向与 Adam、逻辑回归与跨度排序、校准收缩与温度缩放）均为本仓库纯 NumPy 原创实现。
- **数据来源与许可证**：
  - OpenAlex（`https://api.openalex.org/`）：CC0 1.0 公共领域，引用 Priem et al. (2022), arXiv:2205.01833。
  - XQuAD（`https://github.com/deepmind/xquad`）：CC BY-SA 4.0（基于 Google SQuAD dev 的多语平行翻译，相关论文 Artetxe et al., ACL 2020；Rajpurkar et al., EMNLP 2016）。再分发与修改需保留署名与相同许可证。
  - SQuAD 指标口径（SQuAD 式归一化 F1/EM，Rajpurkar et al., EMNLP 2016）与本地留存的 `train-v1.1.json`（CC BY-SA 4.0，非正式 RAG 噪声源，详见 `data/README.md`）。
- **学术思想参考（非代码复制）**：A*（Hart, Nilsson & Raphael, 1968）、MCTS/UCT（Kocsis & Szepesvári, 2006）、遗传算法（Goldberg, 1989）、温度缩放（Guo et al., ICML 2017）、对比预测编码 InfoNCE（van den Oord et al., 2018）、RAG/DPR（Lewis et al., 2020; Karpukhin et al., 2020）、SQuAD 跨度特征基线与 DrQA（Rajpurkar et al., 2016; Chen et al., 2017）、Self-RAG / CRAG / RARR / FActScore（Asai et al., 2024; Yan et al., 2024; Gao et al., 2023; Min et al., 2023）。
