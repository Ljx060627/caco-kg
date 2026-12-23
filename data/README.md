# 数据准备与许可证说明（Data Sources & Licenses）

本仓库不提交任何原始数据集大文件（`data/raw/` 与 `data/processed/` 均已写入 `.gitignore`）。所有实验数据均来自**公开可获取**来源，可通过脚本或下列官方地址复现。

## 1. 学术知识图谱：OpenAlex（CC0 公共领域）

- **来源**：OpenAlex 官方 REST API `https://api.openalex.org/works`。
- **许可证**：CC0（开放公共领域）。
- **获取方式**：运行
  ```bash
  python scripts/fetch_data.py --config configs/experiments.yaml
  ```
  默认按子领域索引过滤（`primary_topic.subfield.id` ∈ `1702, 1706, 1710, 1712, 1709`，发表年份 ≥ 2015，`type=article`，按被引量降序）抓取主文献，并按 `openalex_id` 批量抓取高频参考文献以补全引文链中间节点。
- **网络与环境变量**：校园共享 IP 匿名请求偶发 HTTP 429，脚本内置指数退避重试与逐页磁盘缓存（`data/raw/openalex_page_*.json`）。若拥有 OpenAlex API Key，可通过环境变量 `OPENALEX_API_KEY` 提供（可选 `OPENALEX_MAILTO` 加入礼貌池）。
- **图谱构建**：实体类型含 `Paper, Author, Institution, Venue, Country, Topic, Subfield, Field`；本体 `owl:inverseOf` 物化 `wrote`（`authored_by` 逆）与 `cited_by`（`cites` 逆）边，并在 `provenance` 中显式标注 `ontology:inverseOf(...)`，与直接断言边区分。产生式规则前向链派生的辅助谓词（如 `works_in_country`）单独存储，不污染多跳路径的跳数定义。

## 2. 低资源多语言问答：XQuAD（CC BY-SA 4.0）

- **来源**：`google-deepmind/xquad` 官方仓库中的 `xquad.<lang>.json`（基于 SQuAD dev 构建的 10 语言平行问答数据集）。
- **规模**：每种语言 1,190 个问题、48 篇文章、240 个段落；各语言间问题 `id` 与段落位置一一平行对齐，同时翻译了问题与段落（答案为目标语言中的原文片段）。
- **本项目使用语言**：`en, zh` 用于双语/跨语言对照，低资源测试语言为 `th`（泰语）、`hi`（印地语）、`ar`（阿拉伯语）、`vi`（越南语）。
- **官方下载地址**：
  `https://github.com/google-deepmind/xquad/tree/master/xquad`
- **本地放置路径**：`data/raw/xquad/xquad.{en,zh,th,hi,vi,ar}.json` 及 `CC-BY-SA4.0.txt`。
- **许可证**：Creative Commons Attribution-ShareAlike 4.0（CC BY-SA 4.0），使用时需保留署名与许可证说明（许可证副本放在 `data/raw/xquad/CC-BY-SA4.0.txt`）。

## 3. 检索噪声段落库：SQuAD v1.1 训练集（CC BY-SA 4.0）

- **来源**：SQuAD v1.1 官方训练集 `train-v1.1.json`。
- **官方地址**：`https://rajpurkar.github.io/SQuAD-explorer/`（`https://data.cs.stanford.edu/.../train-v1.1.json` 镜像亦可用）。
- **用途**：随机抽取约 2,000 个段落作为外部检索噪声干扰文档（SQuAD 官方训练集与开发集文章互斥，且与 XQuAD 的 240 个金标段落做标题与内容去重校验，避免把测试答案原文重复灌入干扰库）。干扰库与 240 个目标语言金标段落混合形成“小规模多语言金标知识 + 大规模外语噪声”的低资源检索环境。
- **许可证**：CC BY-SA 4.0。

## 4. 数据划分与防泄漏原则

- 多跳图谱问答按**全局起点实体**划分 train / val / test（60% / 20% / 20%，按起点类型分层），同一实体不会跨集合出现，由 `verify_no_entity_leakage` 断言检查。
- GA 启发权重、校准温度与特征变换超参数、对比编码器训练只使用 train / val 或支持集；测试集只在配置与超参数固定后评估一次。
- XQuAD 对比编码器训练仅使用**文章不相交**的训练文章子集的问题-段落平行对，测试问题的金标段落不作为训练正样本或挖掘的难负样本出现。
