# CaCoKG 系统架构说明（Architecture）

本文档说明 CaCoKG 的模块边界、数据流、离线模拟器隔离设计与 REST 接口契约。完整入口说明见根目录 `README.md`，实验数字见 `docs/experiments.md`。

## 1. 分层模块总览

CaCoKG 采用标准 `src` 布局，包名为 `caco_kg`。核心算法层不依赖 Flask；Web 层只做参数校验、方法名白名单映射和结果序列化，从而保证核心算法既可脱离服务器单独测试，也可被 Web 后端复用。

| 子包/模块 | 路径 | 核心职责 | 关键设计约束 |
| --- | --- | --- | --- |
| 属性图与规则 | `src/caco_kg/kg/`（`graph.py`, `builder.py`, `rules.py`, `linking.py`） | OpenAlex 文献/作者/机构/主题实体构建；RDFS 逆边物化（`owl:inverseOf`）；产生式规则前向链派生；实体链接候选生成 | 物化边与规则派生边独立存储并带 `provenance` 标记，不伪造原始引文边；多跳计数保持原始与合法本体边一致 |
| 搜索内核 | `src/caco_kg/search/`（`kernels.py`, `heuristics.py`） | BFS、A*、MCTS（UCT）、GA 启发权重进化、九维可校验特征 `build_feature_vector` | A* 优先级 `f=g+h`、平局 `-h`；MCTS 模拟预算与 `c_puct` 公开在配置中 |
| 小样本校准 | `src/caco_kg/calib/`（`fewshot.py`, `value_model.py`） | 收缩特征均值/方差估计（FMC）、对角 CORAL/DAR 仿射对齐、原型自适应门控（PAU）、温度缩放与 2 折交叉验证 NLL 守护组合选择 | 只用验证/支持集统计量；样本极少时自动退回 `temperature_only` 防止过拟合 |
| 对比表示与校验 | `src/caco_kg/contrastive/`（`encoder.py`, `rerank.py`, `factcheck.py`） | 纯 NumPy 哈希文本编码 `TextHasher` + 双塔投影 `W_q, W_d`（InfoNCE + 手写反向传播 + Adam）；多正例假阴性掩码；KG 路径四重校验与文本证据支持度校验 | `positive_group_ids` 保证平行翻译对不在批内互为负样本；校验器不接触金标答案 |
| 语义引导与护栏 | `src/caco_kg/llm/`（`simulator.py`, `guard.py`, `client.py`） | 离线 `SimulatedGuidance`（可控链接噪声/幻觉翻转）；Token/预算护栏；OpenAI 兼容 HTTP 客户端 | 默认 `enable_live_llm=False`，未显式开启绝不请求外部 API |
| 统一推理编排 | `src/caco_kg/pipeline.py` | 多方法统一接口 `run_method`：先验融合 A*、候选池排序、四重校验、反馈自修正、安全拒答 | 自修正只调整搜索端超参与上游锚点假设，复检始终使用同一严格阈值校验器 |
| 文本 RAG 旁路 | `src/caco_kg/rag/`（`retrieval.py`, `rag_pipeline.py`, `offline_generator.py`） | BM25、基础哈希向量、对比向量索引；候选池并集重排与分差过滤；`RAGPipeline` 初稿—校验—修订—拒答；离线阅读器 | 训练/标定/测试文章严格三分；修订阶段可见上下文扩至 `top_k+3` |
| 问答与指标 | `src/caco_kg/qa/`, `src/caco_kg/eval/` | T1–T10 问答模板生成、起点实体防泄漏切分、Acc/F1/HR/ECE 计算 | 运行前 `verify_no_entity_leakage` 断言起点实体不跨集合 |
| Web 服务 | `src/caco_kg/server/`（`app.py`, `static/`） | Flask 应用工厂 `create_app`、REST API、原生 HTML/CSS/SVG/JS 三标签页前端 | 前端零外部 npm/CDN 依赖，离线内网可直接运行 |

## 2. KG 推理四阶段数据流

1. **离线建模与校准**：`kg.json`（6,828 实体、27,289 边）+ RDFS 物化 9,228 条逆边（`prov` 记为 `ontology:inverseOf(...)`）→ 起点实体切分（train 831 / val 286 / test 283，共 1,400 题，`no_entity_leakage=True`）→ 鲁棒 GA 在干净与含噪验证条件联合进化权重向量 `w`（长度 10，含偏置 `w[0]`），小样本校准器在验证支持集统计量上拟合并在交叉验证守护下选择模式（正式模式 `temperature_only`, `T=1.0`）。
2. **在线先验增强搜索**：对每个查询抽取九维特征 `f0..f8`：
   - `f0` 关系/终点类型匹配指示；
   - `f1` 桥锚点命中掩码；
   - `f2` 到目标类型的归一距离 `min(2, dist/max_hop)`（源码精确形式见 `heuristics.py`）；
   - `f3` 出度平滑项 `log(1+deg)/5`；
   - `f4` 桥文本与节点标签 bigram Dice；
   - `f5` 对比编码器意图余弦映射到 `[0,1]` 后的值；
   - `f6` 问题与关系+目标名词法 Dice；
   - `f7` 经分歧门控修正后的语义引导分；
   - `f8` 深度进度 `depth / max_hop`。
   线性启发得分 `s_lin = sigmoid(w0 + sum(w_i * f_{i-1}))`，完整方法把作用于 `f7_llm_score` 的引导项固定设为 `CACO_LLM_WEIGHT=0.8` 后与价值模型概率 `p_val` 按 `alpha=0.45` 融合：`s = 0.55*s_lin + 0.45*p_val`，再令 `h=(L-d)*(1-s)`、`g=d`、`f=g+h` 进行 A* 扩展。
3. **候选池排序与四重事实校验**：候选路径按启发得分降序提交 `check_kg_path`：① 跳数精确等于 `L`；② 每条边在图中真实存在且关系起止 schema 与终点类型 `== answer_type` 匹配；③ 路径关系序列与问题意图的对比余弦 `>= min_intent_sim`（验证集 Youden's J 选定 `-0.05`）且桥表面对齐 `anchor_score >= 0.25`（桥表面分综合意图 0.45、锚点 0.35、来源可靠度 0.20）。返回首个通过校验的候选，并附带完整证据链。
4. **反馈驱动有界自修正与拒答**：首轮候选全部失败且预算未耗尽时：置 `linked_bridge_id=None` 解除可疑锚点绑定；把门控后语义权重减半（`0.8 -> 0.4`）；把对比意图相关权重提升（`w *= 1.35 + 0.2`）；门控斜率放大 `beta *= 1.5`；以 `max(20, B//2)`（默认 60）预算二次 A*，并用**同一严格阈值**复检。复检仍失败则返回 `UNKNOWN`（`abstained=True`，`self_corrected=True`）。

## 3. 对比编码器多正例掩码机制

XQuAD 中同一 Wikipedia 段落对应多道问题，而中英平行段落又成对出现。传统逐行构造 `(q_L, doc_L)` 与 `(q_L, doc_en)` 放进同一个 mini-batch 时，对于第 `2i` 行，第 `2i+1` 列（即平行英文正样本 `doc_en`）会被当作负样本参与 softmax 分母——**梯度同时要求拉近和推远同一个跨语语义对，形成假阴性互斥**。

修复方式是在 `ContrastiveEncoder.train` 中支持 `positive_group_ids`（与 `mask_duplicate_positives` 并存）：
- 构造 `(q, doc_L)` 行时记录组号 `idx`，紧接着构造 `(q, doc_en)` 行时记录**同一个组号 `idx`**；
- 对批内所有满足 `group[i] == group[j]` 且 `i != j` 的非对角位置，把 InfoNCE `logits[i, j]` 置为 `-1e9`（掩码在 softmax 与求导之前生效，对应梯度自动为 0）；
- 对角线正样本 `logits[i, i]` 永不掩码。

这样既保留了 `q_L -> doc_L`（单语对齐）和 `q_L -> doc_en`（跨语平行对齐）两路梯度，又消除了同组平行证据之间的排斥项。

## 4. 低资源 RAG 旁路证据链

`RAGPipeline` 的方法族定义保持严格消融结构：

- **B0**：`method="native_llm"`，无检索，直接调用注入客户端的闭卷分支（模拟参数记忆猜测或拒答）。
- **B1**：等长单语池 `pool_l_only`（测试 L 段 + 训练切分 L 噪声补齐到与双语池等长），`base_vec` 未训练哈希向量检索前 5 篇 + 阅读器初稿（无校验）。
- **B3**：冻结 `TextHasher(512), proj_dim=512, seed=999` 编码器 + 验证集选出的词法融合权重 `lw_b3` 检索 + 同一阅读器初稿（无校验、无过滤）。
- **M1**：在 0..21 上以真实三元组 `(q_L, doc_L, doc_en)` 训练且开启跨语平行组掩码的双语对比编码器 + `lw_m1` 检索 + 同一阅读器初稿（无过滤、无校验）。
- **M2**：M1 编码器与 `lw_m1` + 在验证集 22..27 上标定的 `filter_margin` 质量过滤 + 同一阅读器初稿（无校验）。候选池由对比索引 top-`candidate_k` 与 BM25 top-`candidate_k` 并集截断至 `rerank_topn`，按 `(1-lw)*con_score + lw*bm_norm` 混合排序，并剔除 `con_score < top1_con_score - filter_margin` 的低分候选。
- **M3**：与 M2 相同的检索器与阅读器配置，但 `method="caco_full"`：初稿用前 `top_k`（5）篇上下文，若 `check_text_support` 未通过则注入 `HALLUCINATION WARNING` 告警，并用扩展后的最多 `top_k+3`（8）篇证据做一轮定向修订；修订答案为拒答标记、或未通过复检、或修订最高候选置信分低于 `rev_min_score` 时输出 `UNKNOWN` 安全拒答。

### 离线模拟阅读器特征与训练/推理一致性

`OfflineSimulatedLLMClient` 实现与真实 HTTP 客户端一致的 `complete_raw(system_prompt, user_prompt, max_tokens)` 接口，解析 `<user_prompt>` 中的 `Evidence passages` 段落块：

- 候选抽取按句切分，中文 CJK 连续段、数字与千分位、拉丁单词/短语、年代区间、泰语按助词切分，**不跨标点/数字边界拼接**；
- `candidate_feature_rows` 是训练与推理唯一的同源特征入口：每段先选最多 3 句上下文相关句，抽候选跨度、按紧凑归一化字符串去重并过滤纯虚词黑名单，计算 20 维通用局部特征（上下文 bigram 覆盖率、句内覆盖、问题词回显率、长度桶、数字/年代/人物形态特征与偏置项）；
- `fit_span_ranker` 仅用 0..21 训练文章的真实 BM25 top-5 检索上下文（**不向阅读器上下文注入金标段落**），以候选跨度与训练问题金标 `F1>=0.5` 为硬标签做**组内 listwise softmax 交叉熵**训练（L2 正则只作用于非偏置列，标准化均值/方差在训练结束后精确折叠回原始特征权重 `w_raw`）；
- 测试阶段模拟阅读器不接触金标，只在初稿生成时按公开概率 `draft_fabrication_prob=0.32` 模拟幻觉，注入一个不在检索上下文里的训练干扰词——这保证了 `M3` 校验器面对的幻觉是真实未被上下文支持的错误字符串，而非人为调标签。

## 5. 文本事实一致性校验 `check_text_support`

位于 `src/caco_kg/contrastive/factcheck.py`：
- `overlap = content_overlap_ratio(clean_answer, joined_ref)`（内容词元重叠率）；
- `substring_hit`：归一化答案是否为参考证据拼接串的子串（原样证据片段直接判为落地）；
- `best_sem`：问题+答案拼接文本经当前编码器编码后与参考段落向量的最大余弦相似度；
- 通过条件：`(overlap >= min_overlap or substring_hit)` 且 `(best_sem >= min_semantic_sim or substring_hit)`。

`min_overlap` 在训练文章 0..21 上通过正样本（真实答案片段）与负样本（跨文章随机配对片段）的 Youden's J 标定（当前值 `0.80`）。所有校验只读取检索文本与问题，不读取测试金标。

## 6. REST API 与前端状态管理

后端入口 `caco_kg.server.app:create_app`，默认 `enable_live_llm=False`。启动后 `/api/health` 返回 KG 规模、模型加载状态与 `live_llm_available`（默认 `false`）。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 服务存活、KG 实体/边规模、模型加载与离线模式标志 |
| GET | `/api/presets` | 从留出测试集整理的演示预设案例（含黄金案例 A、B 参数） |
| GET | `/api/sample` | 随机返回一条测试问题 |
| POST | `/api/query` | 接收问题/预设参数与 1–6 个方法键，返回答案、路径、候选校验日志、自修正轨迹与 SVG 子图数据 |
| GET | `/api/experiments` | 聚合 `results/` 下正式离线实验汇总 JSON（KG 与 RAG）供看板渲染 |
| GET | `/api/graph_stats` | KG 统计与抽样示例子图 |

前端 `src/caco_kg/server/static/` 包含 `index.html`、`app.js`、`styles.css`：
1. **交互推理对抗**：预设下拉框、链接噪声与模拟幻觉率滑块、多方法选择、结果卡片（绿色命中/红色幻觉误答/黄色自修正拒答状态）、SVG 证据链路径高亮和候选校验日志面板；
2. **实验结果看板**：从 `/api/experiments` 读取正式 JSON 渲染主压力/干净条件表、消融表、ECE 表、离线 RAG 表及曲线图；
3. **方法与架构**：展示从课堂问题链到 CaCoKG 闭环的方法映射说明。

## 7. 安全、隐私与密钥边界

- 所有密钥仅从环境变量或本地未跟踪配置读取，`.env`、`.env.local` 均在 `.gitignore` 中；仓库仅提交空值样例 `.env.example`。
- CI 工作流权限声明 `permissions: contents: read`，第三方 Action 使用官方主版本标签。
- 仓库扫描与 PR 前检查覆盖个人隐私标识、本地用户绝对路径与常见 API Key 形态；个人身份信息不进入公开代码、提交历史、PR 或 Release 文本。
