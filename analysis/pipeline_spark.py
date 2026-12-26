# -*- coding: utf-8 -*-
"""
抗菌肽序列空间的冗余结构与聚类分析 —— Spark 分析流水线

输入: data/uniprot_kw0929.tsv  (UniProtKB keyword KW-0929, TSV)
输出: results/*.csv, results/meta.json
运行: python pipeline_spark.py
"""
import os, sys, glob, re, time, json, argparse, math

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd

from pyspark.sql import SparkSession, functions as F, types as T, Window
from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA, MinHashLSH
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}

KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5,
      'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8,
      'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}

PKA_SIDE = {'D': 3.9, 'E': 4.1, 'C': 8.5, 'Y': 10.1, 'H': 6.5, 'K': 10.8, 'R': 12.5}
PKA_NTERM = 8.6
PKA_CTERM = 3.6

FEATURE_NAMES = [f"aa_{a}" for a in AA] + [
    "log_length", "net_charge", "gravy", "aromaticity", "pI"]


def compute_features(seq):
    n = len(seq)
    cnt = [0] * 20
    for ch in seq:
        j = AA_IDX.get(ch)
        if j is not None:
            cnt[j] += 1
    comp = [c / n for c in cnt]
    charge = seq.count('K') + seq.count('R') - seq.count('D') - seq.count('E') + 0.1 * seq.count('H')
    gravy = sum(KD.get(ch, 0.0) for ch in seq) / n
    arom = sum(cnt[AA_IDX[a]] for a in "FWY") / n

    def q_at(ph):
        pos = 1.0 / (1.0 + 10 ** (ph - PKA_NTERM))
        pos += sum(seq.count(a) / (1.0 + 10 ** (ph - pka)) for a, pka in PKA_SIDE.items() if pka > 7)
        neg = 1.0 / (1.0 + 10 ** (PKA_CTERM - ph))
        neg += sum(seq.count(a) / (1.0 + 10 ** (pka - ph)) for a, pka in PKA_SIDE.items() if pka < 7)
        return pos - neg

    lo, hi = 0.0, 14.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if q_at(mid) > 0:
            lo = mid
        else:
            hi = mid
    pi = (lo + hi) / 2
    return [float(x) for x in comp] + [float(math.log10(n)), float(charge), float(gravy), float(arom), float(pi)]


def kmer_index_set(seq, k=3):
    return {(AA_IDX.get(seq[i], 0) * 400 + AA_IDX.get(seq[i + 1], 0) * 20 + AA_IDX.get(seq[i + 2], 0))
            for i in range(len(seq) - 2)}


def make_spark():
    # Optional: put a JDK 17 under ./jdk17/jdk-* to pin the runtime;
    # otherwise PySpark falls back to the system JAVA_HOME / java on PATH.
    local_jdk = sorted(glob.glob(os.path.join(BASE, "jdk17", "jdk-*")))
    if local_jdk:
        jh = local_jdk[0]
        os.environ["JAVA_HOME"] = jh
        os.environ["PATH"] = os.path.join(jh, "bin") + os.pathsep + os.environ["PATH"]
    pyth = sys.executable
    os.environ["PYSPARK_PYTHON"] = pyth
    os.environ["PYSPARK_DRIVER_PYTHON"] = pyth
    os.environ["PYTHONPATH"] = (os.path.join(BASE, "analysis") + os.pathsep
                                + os.environ.get("PYTHONPATH", ""))
    spark = (SparkSession.builder.appName("AMP-Spark-Analysis").master("local[1]")
             .config("spark.pyspark.python", pyth)
             .config("spark.pyspark.driver.python", pyth)
             .config("spark.executorEnv.PYTHONPATH", os.environ["PYTHONPATH"])
             .config("spark.driver.memory", "6g")
             .config("spark.driver.maxResultSize", "2g")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", "2")
             .config("spark.sql.execution.pyspark.udf.faulthandler.enabled", "true")
             .config("spark.python.worker.faulthandler.enabled", "true")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=os.path.join(BASE, "data", "uniprot_kw0929.tsv"))
    ap.add_argument("--out", default=os.path.join(BASE, "results"))
    ap.add_argument("--minlen", type=int, default=10)
    ap.add_argument("--maxlen", type=int, default=100)
    ap.add_argument("--kmin", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="debug only")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    spark = make_spark()

    # ---------- 1. 读取原始 TSV ----------
    raw = spark.read.text(args.tsv)
    rows = raw.filter(~F.col("value").startswith("Entry\t")).filter(F.col("value").contains("\t"))
    parts = F.split(F.col("value"), "\t")
    df = rows.select(
        parts.getItem(0).alias("entry"),
        parts.getItem(1).alias("protein_name"),
        parts.getItem(2).alias("organism"),
        parts.getItem(3).alias("organism_id"),
        parts.getItem(4).alias("lineage"),
        parts.getItem(5).cast("int").alias("length"),
        parts.getItem(6).alias("sequence"),
        parts.getItem(7).alias("reviewed"),
    ).filter(F.col("sequence").isNotNull())
    if args.limit:
        df = df.limit(args.limit)
    df.cache()
    n_raw = df.count()
    print(f"[1] raw records: {n_raw}", flush=True)

    # ---------- 2. 清洗 ----------
    valid_regex = "^[ACDEFGHIKLMNPQRSTVWY]+$"
    valid = df.filter(F.col("sequence").rlike(valid_regex))
    clean = (valid.filter((F.col("length") >= args.minlen) & (F.col("length") <= args.maxlen))
                  .dropDuplicates(["entry"])
                  .withColumn("domain", F.regexp_extract("lineage", r"(Bacteria|Eukaryota|Archaea|Viruses) \((?:domain|superkingdom)\)", 1))
                  .withColumn("phylum", F.regexp_extract("lineage", r"([^,;]+?) \(phylum\)", 1)))
    clean = clean.withColumn("phylum", F.when(F.col("phylum") == "", F.lit("Unassigned")).otherwise(F.col("phylum")))
    clean = clean.withColumn("domain", F.when(F.col("domain") == "", F.lit("Other")).otherwise(F.col("domain")))
    clean.cache()
    n_clean = clean.count()
    stats = {
        "raw_records": n_raw,
        "valid_alphabet": valid.count(),
        "in_length_range": valid.filter((F.col("length") >= args.minlen) & (F.col("length") <= args.maxlen)).count(),
        "analysis_records": n_clean,
        "minlen": args.minlen, "maxlen": args.maxlen,
        "reviewed": clean.filter(F.col("reviewed") == "reviewed").count(),
        "unique_sequences_exact": clean.select("sequence").distinct().count(),
    }
    print("[2] clean:", stats, flush=True)

    # ---------- 3. 特征提取 (UDF) ----------
    feat_schema = T.ArrayType(T.DoubleType())
    feat_udf = F.udf(lambda s: compute_features(s), feat_schema)
    feat_df = clean.withColumn("features", feat_udf(F.col("sequence")))
    for _i in range(len(FEATURE_NAMES)):
        feat_df = feat_df.withColumn(f"f{_i}", F.col("features").getItem(_i))
    feat_df = feat_df.cache()
    n_feat = feat_df.count()
    print(f"[3] features computed: {n_feat}", flush=True)

    # ---------- 4. MinHash LSH 近重复检测 ----------
    def kmer_vec(seq):
        idx = sorted(kmer_index_set(seq))
        return Vectors.sparse(8000, idx, [1.0] * len(idx))
    kvec_udf = F.udf(kmer_vec, VectorUDT())
    lsh_df = clean.select("entry", "sequence").withColumn("kvec", kvec_udf(F.col("sequence"))).cache()
    lsh = MinHashLSH(inputCol="kvec", outputCol="hashes", numHashTables=8, seed=42)
    lsh_model = lsh.fit(lsh_df)
    pairs = lsh_model.approxSimilarityJoin(lsh_df, lsh_df, threshold=0.80, distCol="approxDist")
    pairs = pairs.select(
        F.col("datasetA.entry").alias("a"), F.col("datasetB.entry").alias("b"),
        F.col("datasetA.sequence").alias("sa"), F.col("datasetB.sequence").alias("sb"))
    pairs = pairs.filter(F.col("a") < F.col("b")).dropDuplicates(["a", "b"]).cache()
    cand = pairs.count()
    print(f"[4] LSH candidate pairs: {cand}", flush=True)

    def exact_jac(sa, sb):
        ka = {sa[i:i + 3] for i in range(len(sa) - 2)}
        kb = {sb[i:i + 3] for i in range(len(sb) - 2)}
        u = len(ka | kb)
        return len(ka & kb) / u if u else 0.0
    jac_udf = F.udf(exact_jac, T.DoubleType())
    pairs = pairs.withColumn("jaccard", jac_udf("sa", "sb")).filter(F.col("jaccard") >= 0.80).cache()
    pair_rows = pairs.select("a", "b", "jaccard").collect()

    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)
    for r in pair_rows:
        union(r["a"], r["b"])
    comp = {e: find(e) for e in [r["entry"] for r in clean.select("entry").collect()]}
    n_fam = len(set(comp.values()))
    print(f"[4] verified pairs: {len(pair_rows)}, families: {n_fam}", flush=True)

    fam_schema = T.StructType([T.StructField("entry", T.StringType()), T.StructField("family", T.StringType())])
    fam_df = spark.createDataFrame([(e, g) for e, g in comp.items()], fam_schema)
    full = feat_df.join(fam_df, "entry")
    fam_stats = (full.groupBy("family").agg(F.count("*").alias("family_size"),
                                            F.countDistinct("organism_id").alias("family_taxa")))
    full = full.join(fam_stats, "family")
    w = Window.partitionBy("family").orderBy(F.desc("length"), F.desc("reviewed"), F.asc("entry"))
    full = full.withColumn("rn", F.row_number().over(w)).withColumn("is_rep", F.col("rn") == 1).drop("rn").cache()
    reps = full.filter(F.col("is_rep")).cache()
    n_rep = reps.count()
    print(f"[4] representatives: {n_rep}", flush=True)

    # ---------- 5. 标准化 + PCA + KMeans (在家族代表上拟合) ----------
    feat_cols_in = [f"f{i}" for i in range(len(FEATURE_NAMES))]
    vec_asm = VectorAssembler(inputCols=feat_cols_in, outputCol="raw_vec")
    reps_vec = vec_asm.transform(reps).select("entry", "raw_vec")
    scaler = StandardScaler(inputCol="raw_vec", outputCol="scaled_vec", withMean=True, withStd=True)
    scaler_model = scaler.fit(reps_vec)
    reps_scaled = scaler_model.transform(reps_vec).cache()
    all_scaled = scaler_model.transform(vec_asm.transform(full).select("entry", "raw_vec")).cache()

    pca_k = 10
    pca = PCA(k=pca_k, inputCol="scaled_vec", outputCol="pca_vec")
    pca_model = pca.fit(reps_scaled)
    reps_pca = pca_model.transform(reps_scaled).cache()
    all_pca = pca_model.transform(all_scaled).cache()
    explained = [float(x) for x in pca_model.explainedVariance.toArray()]
    print("[5] PCA explained:", [round(x, 4) for x in explained], flush=True)

    evaluator = ClusteringEvaluator(featuresCol="pca_vec", predictionCol="prediction",
                                    metricName="silhouette", distanceMeasure="squaredEuclidean")
    k_results = []
    best = None
    for k in range(args.kmin, args.kmax + 1):
        km = KMeans(featuresCol="pca_vec", predictionCol="prediction", k=k, seed=42, maxIter=100, tol=1e-6)
        m = km.fit(reps_pca)
        pred = m.transform(reps_pca)
        sil = evaluator.evaluate(pred)
        k_results.append({"k": k, "silhouette": float(sil), "cost": float(m.summary.trainingCost)})
        print(f"[5] K={k} silhouette={sil:.4f} cost={m.summary.trainingCost:.1f}", flush=True)
        if best is None or sil > best[0]:
            best = (sil, k, m)
    sil_best, k_best, km_model = best
    print(f"[5] selected K={k_best} silhouette={sil_best:.4f}", flush=True)

    rep_pred = km_model.transform(reps_pca).select("entry", F.col("prediction").alias("cluster"))
    all_pred = km_model.transform(all_pca).select("entry", F.col("prediction").alias("cluster_all"))

    out = full.join(rep_pred, "entry", "left").join(all_pred, "entry", "left")
    out = out.withColumn("cluster", F.when(F.col("is_rep"), F.col("cluster")).otherwise(F.lit(None).cast("int")))
    out.cache()

    # ---------- 6. 输出 ----------
    out.select("entry", "organism", "organism_id", "domain", "phylum", "length", "sequence", "reviewed",
               "family", "family_size", "family_taxa", "is_rep", "cluster", "cluster_all") \
       .toPandas().to_csv(os.path.join(args.out, "entries.csv"), index=False, encoding="utf-8-sig")

    feat_cols = [F.col("features").getItem(i).alias(n) for i, n in enumerate(FEATURE_NAMES)]
    out.select("entry", *feat_cols).toPandas().to_csv(os.path.join(args.out, "features.csv"), index=False, encoding="utf-8-sig")

    pca_arr = F.expr("vector_to_array(pca_vec)")
    pca_cols = [pca_arr.getItem(i).alias(f"pc{i+1}") for i in range(pca_k)]
    reps_pca.select("entry", "prediction", *pca_cols).toPandas().to_csv(os.path.join(args.out, "pca.csv"), index=False, encoding="utf-8-sig")

    pairs.select("a", "b", "jaccard").toPandas().to_csv(os.path.join(args.out, "similar_pairs.csv"), index=False, encoding="utf-8-sig")

    meta = {
        "stats": stats,
        "pca_explained": explained,
        "k_results": k_results,
        "k_best": k_best,
        "silhouette_best": sil_best,
        "lsh_candidate_pairs": int(cand),
        "lsh_verified_pairs": len(pair_rows),
        "families": n_fam,
        "representatives": n_rep,
        "feature_names": FEATURE_NAMES,
        "elapsed_sec": round(time.time() - t_start, 1),
        "spark_version": spark.version,
        "minlen": args.minlen, "maxlen": args.maxlen,
    }
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    spark.stop()
    print("DONE", json.dumps({k: v for k, v in meta.items() if k != "feature_names"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
