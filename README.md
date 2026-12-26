# 基于 Spark 的抗菌肽短序列冗余压缩与理化聚类分析

本仓库是课程大作业《基于 Spark 的抗菌肽短序列冗余压缩与理化聚类分析》的配套代码与汇总结果。分析对象是 UniProtKB 中关键词 `KW-0929`（Antimicrobial）标注的抗菌肽记录，目标不是提出新的抗菌肽预测模型，而是检查公开数据中的近重复结构，并在压缩后的家族代表上描述短序列的理化分组。

## 主要结果

| 环节 | 结果 |
| --- | --- |
| 原始记录 | 66,718 条（`keyword:KW-0929`） |
| 标准氨基酸 + 长度 10–100 aa | 18,408 条 |
| 精确唯一序列 | 16,426 条（重复 1,982 条，10.77%） |
| 3-mer Jaccard ≥ 0.80 近重复家族 | 12,141 个（较原始记录减少 34.04%） |
| 25 维特征 + PCA(10) + KMeans | K=3，轮廓系数 0.240 |
| 簇 × 门类 | χ²=2313.69，Cramér's V=0.309，NMI=0.086 |
| 随机 5 折 vs 家族分组 5 折 | 六组 AUC 差值绝对值 ≤ 0.0032 |

三类簇的理化画像、聚类与分类评估的完整数字见 `results/summary.json`、`results/table_clusters.csv` 与 `results/table_robust.csv`。

## 目录

```text
fetch_uniprot.py            分页下载 UniProt 记录（TSV）
analysis/pipeline_spark.py  Spark 清洗、特征、MinHash LSH 近重复家族、PCA/KMeans
analysis/analyze.py         统计检验、随机/分组交叉验证、6 张 SVG 图
analysis/test_leak.py       六组“随机划分 vs 家族分组划分”的 AUC 对照
results/summary.json        汇总统计（含簇画像、检验、稳健性对照）
results/table_clusters.csv  三类簇的理化画像
results/table_cv.csv        来源域任务的 5 折对照明细
results/table_robust.csv    六组 AUC 对照
figures/fig1..fig6.svg      6 张矢量图（论文插图）
```

原始数据 `data/uniprot_kw0929.tsv` 约 52 MB，未纳入仓库，可由下载脚本重新获取。完整的 `entries.csv`（18,408 行）和 `features.csv` 由 `pipeline_spark.py` 生成。

## 环境

- Python 3.13（3.10 及以上应可运行）
- PySpark 4.3.0 + JDK 17
- numpy 2.5、pandas 3.1、scikit-learn 1.10、scipy 1.18、matplotlib 3.11（本文实际运行版本）

```bash
pip install -r requirements.txt
```

PySpark 需要可用的 Java 17。脚本会优先使用仓库根目录下的 `jdk17/jdk-*`（可选），否则使用系统 `JAVA_HOME` / `PATH` 中的 `java`。画图需要中文字体（脚本优先使用 SimHei / Microsoft YaHei）。

## 运行

```bash
# 1. 下载数据（约 52 MB，写入 data/uniprot_kw0929.tsv）
python fetch_uniprot.py

# 2. Spark 主流程（清洗 + 特征 + MinHash LSH + 聚类）
python analysis/pipeline_spark.py --tsv data/uniprot_kw0929.tsv --out results

# 3. 统计、检验与 SVG 图（在 figures/ 生成 fig1..fig6）
python analysis/analyze.py

# 4. 近重复泄漏对照（覆盖写出 results/table_robust.csv）
python analysis/test_leak.py
```

`pipeline_spark.py` 在 `local[1]` 模式下运行；数据量不大，换成 `local[*]` 或多机时只需调整 `master` 与分区数。随机种子统一为 42，重复运行的结果应一致；不同依赖版本可能有末位差异。

## 方法口径

- **清洗**：仅保留由 20 种标准氨基酸组成的序列，长度限定为 10–100 aa。
- **特征**：20 种氨基酸频率、`log10(长度)`、侧链净电荷（His 计 0.1）、GRAVY、芳香性（F/W/Y）与 Henderson–Hasselbalch 估算的 pI，共 25 维。
- **近重复**：3-mer 集合 Jaccard ≥ 0.80。MinHash LSH 只负责产生候选对，是否合并由精确 Jaccard 决定；并查集取连通分量作为家族，每个家族按“最长 → reviewed → accession 字典序”选一个代表。
- **聚类**：对家族代表的 25 维特征标准化，保留前 10 个主成分，KMeans 取 K=2..12 中轮廓系数最高者（K=3）。
- **检验**：簇 × 前八门类列联表的 Pearson χ²、Cramér's V、标准化残差；簇与门类的 NMI 用 500 次置换检验。

## 数据来源与说明

- 数据：UniProtKB REST API，检索式 `keyword:KW-0929`，字段为 accession、protein_name、organism_name、organism_id、lineage、length、sequence、reviewed。数据版权与使用条款归 UniProt 所有，本仓库仅提供获取脚本。
- 本仓库中的数字均来自上述公开数据的计算分析，不涉及湿实验；结果仅描述序列组成与理化层面的分组，不代表抗菌机制或活性结论。

## License

代码与文档采用 [MIT License](LICENSE)。
