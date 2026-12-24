# 数据准备、切分与许可证说明（Data Sources, Splits & Licenses）

本仓库不提交任何原始数据集文件（`data/raw/` 与 `data/processed/` 均在 `.gitignore` 中排除）。所有正式实验数据均来自公开来源，许可证各自遵循其原始声明（代码本身为 MIT 许可证）。

## 1. 学术知识图谱：OpenAlex（CC0 1.0）

- **来源**：OpenAlex 官方 REST API `https://api.openalex.org/works`。
- **许可证**：CC0 1.0 公共领域（Public Domain Dedication）。学术引用：Priem J, Piwowar H, Orr R. *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts*. arXiv:2205.01833, 2022。
- **本地缓存与获取方式**：运行
  ```bash
  python scripts/fetch_data.py --config configs/experiments.yaml
  ```
  默认按 `configs/experiments.yaml` 的 `kg_fetch` 配置抓取计算机科学相关子领域文献（含子领域 `1702, 1706, 1710, 1712, 1709`、起始年份 `from_year`、文献类型 `article` 等条件）并批量补抓高频参考文献以补全引文链中间节点。脚本对分页响应做磁盘缓存（`data/raw/openalex_page_*.json`），内置 HTTP 429 指数退避重试。
- **网络与环境变量**：校园共享出口匿名访问偶发限流，脚本自动重试。可选环境变量 `OPENALEX_API_KEY` 与礼貌池邮箱 `OPENALEX_MAILTO`（变量名样例见 `.env.example`，不需要也不应提交任何真实密钥）。
- **图谱规模与语义分层**：由 `src/caco_kg/kg/builder.py` 构建为 6,828 实体、27,289 条主图边的属性图（8 类实体标签：Author, Country, Field, Institution, Paper, Subfield, Topic, Venue；10 类可遍历关系：`affiliated_with, authored_by, cited_by, cites, has_topic, in_field, in_subfield, located_in, published_in, wrote`）。
  - **RDFS / 本体逆关系物化**：9,228 条逆关系边（如 `wrote` 的逆 `authored_by`），在 `provenance` 中记录 `ontology:inverseOf(...)`，与直接断言边分开溯源；
  - **规则前向链派生事实**：产生式规则派生的辅助谓词单独存放（8,085 条独立派生事实统计口径，见 `results/kg_stats.json`），不混入基础多跳路径计数定义。
- **多跳问答基准与防泄漏**：生成 1,400 道 T1–T10 十类模板问题（每类 140 题），按**全局起点实体**分层划分为 train 831 / val 286 / test 283，`verify_no_entity_leakage` 断言三类起点实体集合两两不相交（`no_entity_leakage=True`）。平均金标答案集合大小 5.73，桥接文本提及率 0.5307。

## 2. 低资源多语言问答：XQuAD（CC BY-SA 4.0）

- **来源仓库**：`https://github.com/deepmind/xquad`（DeepMind 官方仓库中的 `xquad/xquad.<lang>.json`；基于 SQuAD v1.1 开发集构建的多语言平行问答数据集，各语言问题 `id` 与段落位置一一平行对齐）。
- **许可证**：Creative Commons Attribution-ShareAlike 4.0 International（CC BY-SA 4.0）。使用时须署名并遵循相同方式共享。
  - 许可证全文副本已保存在本地 `data/raw/xquad/CC-BY-SA4.0.txt`（获取日期：**2026-12-23**）。
- **本地放置文件与下载日期**（本地文件 mtime 均为 **2026-12-23 21:47**）：
  - `data/raw/xquad/xquad.en.json`（英文平行对照）
  - `data/raw/xquad/xquad.zh.json`（中文）
  - `data/raw/xquad/xquad.th.json`（泰语）
  - `data/raw/xquad/xquad.vi.json`（越南语）
  - `data/raw/xquad/xquad.ar.json`（阿拉伯语）
  - `data/raw/xquad/xquad.hi.json`（印地语——已下载留存，**正式离线 RAG 实验未使用印地语**）
- **数据规模**：每种语言 1,190 个问题、48 篇文章、240 个段落（问题与段落均翻译为目标语言，答案为目标语言段落中的原文跨度；`en` 文件提供平行英文原文段落，用于跨语言平行证据检索指标 `P_hit@5` 和训练三元组的真实英文段落）。
- **官方下载地址**：
  - 仓库主页：`https://github.com/deepmind/xquad`
  - 文件路径形式：`https://github.com/deepmind/xquad/blob/master/xquad/xquad.<lang>.json`
  - 将下载后的 `.json` 原样放入 `data/raw/xquad/` 并保持文件名不变即可复现。

### 2.1 正式离线 RAG 的三分法切分与防泄漏断言（`scripts/run_offline_rag.py`）

正式实验严格按**文章索引**切分，并在运行开始时对三种语言的每篇文章 `normalize_text(context)` 集合做两两交集检查，交集非空立即抛出异常退出：

| 切分 | 文章索引（每语言 48 篇中的位置） | 用途（严格互斥） |
| --- | --- | --- |
| 训练集 Train | `0..21`（22 篇） | 仅用于：① 双语对比编码器 `train_pairs`（真实三元组 `(q_L, doc_L, doc_en)`，第三元取平行英文原文 `en_qmap[qid]["context"]`）与 BM25 困难负样本挖掘；② 监督式跨度排序器 `fit_span_ranker` 的 `l2` 训练权重（特征标签只来自训练集金标，且阅读器上下文只用训练池真实 BM25 top-5 检索结果，**不注入金标段落**）；③ 模拟阅读器闭卷参数记忆 `memory_pairs` 与幻觉干扰词池 `distractor_pool`；④ 检索池 35% 噪声段落来源与 `factcheck_min_overlap` 阈值标定（在 `0..21` 中文正误跨度对上用 Youden's J 选定 `min_overlap`） |
| 标定验证集 Fit-Val | `22..27`（6 篇） | 仅用于在混合候选池（含训练集噪声段落）上标定：`lw_b3`、`lw_m1`（词法-对比融合权重）、`filter_margin`（按验证集实测余弦分差分位数取候选网格，最大化 M2 F1，平局比 HitRate@5）、跨度排序器 `l2`（从 `[0.002, 0.01, 0.05]` 中选验证纯阅读器 F1 最优）以及全局修订拒答阈值 `rev_min_score`（最大化 Chow 拒识效用：答对 +1、错答 −0.5、拒答 0） |
| 冻结测试集 Test | `28..47`（20 篇） | 所有超参数与阈值在 `0..21` 和 `22..27` 上完全冻结后，对 28..47 **只正式评估一次**，不在测试集上做任何模型选择或阈值微调 |

### 2.2 测试候选池规模与噪声构成

- **双语混合池 `pool_bilingual`**：测试文章的 L 段落（20 篇，约 100 段）+ 同位置平行英文段落 + **35%（占混合池比例）来自训练切分 `0..21` 的噪声段落**（偶数索引进 L 训练噪声、奇数索引进 EN 训练噪声，`pool_seed=777`，shuffle 后定长）。35% 的换算公式为：设金标段落池大小 `n_gold = N_L + N_EN`，则噪声总数 `n_noise = round(n_gold * 0.35 / 0.65)`，使噪声占混合池总数的比例恰好约 35%。
- **等长单语对照池 `pool_l_only`**：全部测试 L 段落 + 来自 `0..21` 的 L 噪声段落补齐到与 `pool_bilingual` 完全相等的长度（防止 B1 因候选池更小而在检索指标上占到池规模便宜）。

| 语言 | 测试问题数 | `pool_bilingual` 段落总数 | 噪声占比 | `pool_l_only` 段落总数 | fit 与 test context 交集数 |
| --- | --- | --- | --- | --- | --- |
| `zh` | 465 | 308 | 35.06% | 308 | 0 |
| `th` | 465 | 308 | 35.06% | 308 | 0 |
| `vi` | 465 | 308 | 35.06% | 308 | 0 |
| `ar` | 465 | 308 | 35.06% | 308 | 0 |

四语言合计每种方法正式评估 **1,860 题**（B0/B1/B3/M1/M2/M3 在完全相同的问题集合上做配对比较，显著性用 2,000 次配对 bootstrap 估计）。

## 3. 本地留存的其他数据说明

- 本地 `data/raw/squad/train-v1.1.json`（30.3 MB，SQuAD v1.1 训练集，许可证 CC BY-SA 4.0，官方页面 `https://rajpurkar.github.io/SQuAD-explorer/`）为早期候选噪声池调研阶段下载留存。
- **正式实验不使用该文件作为噪声来源**：正式 KG 噪声来自链接扰动与语义模拟器，正式 XQuAD RAG 的 35% 检索噪声严格取自 XQuAD 训练文章 `0..21`（保证噪声与测试文章主题分布同域但不跨切分泄漏）。该文件不进入仓库、不被正式脚本依赖。
- 评测指标中的 `F1` 与 `EM` 采用 SQuAD 式归一化文本重叠定义（SQuAD 论文：Rajpurkar P, Zhang J, Lopyrev K, et al. *SQuAD: 100,000+ questions for machine comprehension of text*. EMNLP 2016: 2383–2392），中文/泰文等无空格分词语言结合 Unicode 类别保留字符级 bigram/字元重叠处理。

## 4. 模型权重与复现说明

- 本地训练保存的 `results/model_artifacts.npz`（KG 启发权重与校准参数快照，约 0.5 MB）以及本地环境缓存不提交进 Git 仓库（`.gitignore` 已显式排除 `.npz`），仓库只提交文本元数据 `results/model_artifacts_meta.json`（记录 `config`、GA 权重与适应度、校准温度/模式、对比损失轨迹）。
- 完整训练与标定流程可通过第 1、2 节准备的数据及 `README.md` 第 7 节命令从头复现；固定随机种子 `2026, 2027, 2028`（KG 多查询评估）与 `2026`（编码器/阅读器训练种子），模拟器每次调用按 `SHA-256(seed|salt|question)` 为每道题派生独立确定性随机流，因此相同版本代码与相同输入数据可逐位复现正式汇总指标。
