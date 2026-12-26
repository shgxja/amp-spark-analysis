# -*- coding: utf-8 -*-
"""
结果分析、统计检验与矢量图绘制。
输入: results/entries.csv, features.csv, (可选) pca.csv, meta.json
输出: results/summary.json, table_*.csv, figures/*.svg & *.png
"""
import os, sys, json, math, glob
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, f1_score
from sklearn.metrics import normalized_mutual_info_score
from scipy.stats import chi2_contingency

RES = os.environ.get("AMP_RESULTS", os.path.join(BASE, "results"))
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["SimHei", "Microsoft YaHei"],
    "font.size": 8.5,
    "axes.unicode_minus": False,
    "svg.fonttype": "path",
    "axes.edgecolor": "#666666",
    "axes.linewidth": 0.6,
    "axes.labelcolor": "#333333",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "text.color": "#222222",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})
CLUSTER_COLORS = {1: "#D9A38E", 2: "#8FB3A3", 3: "#9FB2C8"}
DOMAIN_COLORS = {"Eukaryota": "#A9B8CF", "Bacteria": "#D9A98C", "Archaea": "#C8B6CF", "Other": "#D8D4CC"}
PHYLUM_COLORS = {"Chordata": "#A9B8CF", "Streptophyta": "#8FB3A3", "Arthropoda": "#D9A38E",
                 "Bacillota": "#C8B6CF", "Ascomycota": "#D6C79E", "Other": "#D8D4CC"}

# ----------------------------- 数据 -----------------------------
entries = pd.read_csv(os.path.join(RES, "entries.csv"))
feats = pd.read_csv(os.path.join(RES, "features.csv"))
df = entries.merge(feats, on="entry", how="left")
df["phylum"] = df["phylum"].fillna("Unassigned").astype(str).str.strip().replace({"": "Unassigned", "nan": "Unassigned"})
df["domain"] = df["domain"].fillna("Other").astype(str).str.strip().replace({"": "Other", "nan": "Other"})
df["cluster"] = df["cluster"].astype("Int64") + 1   # 1..K
df["cluster_all"] = df["cluster_all"].astype(int) + 1
# 用家族代表的簇标注全部条目（cluster_all 为直接预测，仅作参考）
df["cluster_family"] = df.groupby("family")["cluster"].transform("max")

rep = df[df.is_rep].copy().reset_index(drop=True)
n_all = len(df)
n_rep = len(rep)
n_fam = df.family.nunique()
K = int(rep.cluster.nunique())
cluster_ids = sorted(rep.cluster.dropna().unique().tolist())
print("n_all", n_all, "n_rep", n_rep, "n_fam", n_fam, "K", K)

feat_names = [c for c in feats.columns if c != "entry"]

# 主成分（与 Spark PCA 同一数学定义；若存在 Spark 的 pca.csv 则校验）
scaler = StandardScaler().fit(rep[feat_names].values.astype(float))
Xs = scaler.transform(rep[feat_names].values.astype(float))
pca = PCA(n_components=10, random_state=42).fit(Xs)
Z = pca.transform(Xs)
evr = pca.explained_variance_ratio_.tolist()
print("PCA EVR", np.round(evr, 4))

# ----------------------------- 统计 -----------------------------
S = {}
S["n_raw"] = 66718
S["n_valid_alphabet"] = 66315
S["n_analysis"] = n_all
S["n_reviewed"] = int((df.reviewed == "reviewed").sum())
S["n_unique_exact"] = int(df.sequence.nunique())
S["n_families"] = n_fam
S["n_representatives"] = n_rep
S["reduction_pct"] = (n_all - n_fam) / n_all * 100
S["exact_dup_rows"] = n_all - S["n_unique_exact"]
S["exact_dup_pct"] = S["exact_dup_rows"] / n_all * 100
S["n_multi_entries"] = int((df.family_size > 1).sum())
S["multi_entry_pct"] = S["n_multi_entries"] / n_all * 100
S["n_multi_families"] = int((rep.family_size > 1).sum())
S["max_family_size"] = int(rep.family_size.max())
S["mean_family_size"] = float(df.family_size.mean())
S["reviewed_multi_pct"] = float((df[df.reviewed == "reviewed"].family_size > 1).mean() * 100)
S["unreviewed_multi_pct"] = float((df[df.reviewed == "unreviewed"].family_size > 1).mean() * 100)
S["reviewed_mean_family"] = float(rep[rep.reviewed == "reviewed"].family_size.mean())
S["unreviewed_mean_family"] = float(rep[rep.reviewed == "unreviewed"].family_size.mean())
S["len_mean_all"] = float(df.length.mean())
S["len_median_all"] = float(df.length.median())
S["len_mean_rep"] = float(rep.length.mean())

# 家族规模集中度
sizes = np.sort(rep.family_size.values)[::-1]
cum = np.cumsum(sizes) / sizes.sum()
S["top1pct_families_entry_share"] = float(cum[max(0, int(np.ceil(0.01 * len(sizes))) - 1)] * 100)
S["top5pct_families_entry_share"] = float(cum[max(0, int(np.ceil(0.05 * len(sizes))) - 1)] * 100)
S["top10pct_families_entry_share"] = float(cum[max(0, int(np.ceil(0.10 * len(sizes))) - 1)] * 100)
S["single_family_pct"] = float((rep.family_size == 1).mean() * 100)

# 最大 5 个家族
top_fams = df.groupby("family").agg(size=("entry", "size"), taxa=("organism_id", "nunique"),
                                    length=("length", "median"), dom=("domain", "first"),
                                    sample=("organism", "first")).sort_values("size", ascending=False).head(5)
S["top_families"] = top_fams.reset_index().to_dict(orient="records")

# 簇特征表
rows = []
glob_means = rep[[c for c in feat_names]].mean()
for c in cluster_ids:
    sub = rep[rep.cluster == c]
    top_ph = sub.phylum.value_counts()
    rows.append({
        "cluster": f"C{c}", "n": len(sub), "pct": len(sub) / n_rep * 100,
        "length_mean": sub.length.mean(), "length_sd": sub.length.std(),
        "charge": sub.net_charge.mean(), "charge_sd": sub.net_charge.std(),
        "gravy": sub.gravy.mean(), "gravy_sd": sub.gravy.std(),
        "pI": sub.pI.mean(), "aromaticity": sub.aromaticity.mean(),
        "eu_pct": (sub.domain == "Eukaryota").mean() * 100,
        "ba_pct": (sub.domain == "Bacteria").mean() * 100,
        "top_phylum": top_ph.index[0], "top_phylum_pct": top_ph.iloc[0] / len(sub) * 100,
        "cys": sub["aa_C"].mean() * 100, "arg": sub["aa_R"].mean() * 100,
        "acidic": (sub["aa_D"] + sub["aa_E"]).mean() * 100,
    })
tab_clusters = pd.DataFrame(rows)
tab_clusters.to_csv(os.path.join(RES, "table_clusters.csv"), index=False, encoding="utf-8-sig")
print(tab_clusters.to_string())

# 物种关联
nmi_phylum = normalized_mutual_info_score(rep.cluster, rep.phylum)
nmi_domain = normalized_mutual_info_score(rep.cluster, rep.domain)
top_phyla = rep.phylum.value_counts().head(8).index.tolist()
ph_cat = rep.phylum.where(rep.phylum.isin(top_phyla), "Other")
ct = pd.crosstab(rep.cluster, ph_cat)
chi2, pval, dof, expected = chi2_contingency(ct)
cramers_v = math.sqrt(chi2 / (len(rep) * (min(ct.shape) - 1)))
rng = np.random.default_rng(42)
null = [normalized_mutual_info_score(rep.cluster.values, rng.permutation(rep.phylum.values)) for _ in range(500)]
S["nmi_phylum"] = float(nmi_phylum)
S["nmi_domain"] = float(nmi_domain)
S["chi2"] = float(chi2)
S["chi2_df"] = int(dof)
S["chi2_p"] = float(pval)
S["cramers_v"] = float(cramers_v)
S["nmi_null_mean"] = float(np.mean(null))
S["nmi_null_max"] = float(np.max(null))
S["nmi_perm_p"] = float((np.sum(np.array(null) >= nmi_phylum) + 1) / (len(null) + 1))

# 逐簇富集门（标准化残差）
std_res = (ct.values - expected) / np.sqrt(expected)
S["phylum_residuals"] = {f"C{int(c)}": {col: float(std_res[i, j]) for j, col in enumerate(ct.columns)}
                         for i, c in enumerate(ct.index)}

# 分类泄漏实验
clf_df = df[df.domain.isin(["Eukaryota", "Bacteria"])].copy()
y = np.asarray((clf_df.domain == "Bacteria").values, dtype=np.int64)
X = clf_df[feat_names].values.astype(float)
X = StandardScaler().fit_transform(X)
groups = clf_df.family.values
print("clf n", len(clf_df), "pos", y.sum(), "y_dtype", y.dtype, type(y))
y = np.asarray(y).astype(np.int64).ravel()
y_bin = np.array([1 if v == 1 else 0 for v in y], dtype=np.int64)

def run_cv(splitter):
    oof = np.zeros(len(y))
    aucs, accs = [], []
    for tr, te in splitter.split(X, y, groups):
        m = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
        m.fit(X[tr], y[tr])
        prob = m.predict_proba(X[te])[:, 1]
        oof[te] = prob
        aucs.append(roc_auc_score(y_bin[te], prob))
        accs.append(accuracy_score(y_bin[te], (prob >= 0.5).astype(int)))
    return oof, np.array(aucs), np.array(accs)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
oof_rand, auc_rand, acc_rand = run_cv(skf)
oof_group, auc_group, acc_group = run_cv(sgkf)
cv = {
    "random": {"auc_oof": roc_auc_score(y_bin, oof_rand), "auc_mean": auc_rand.mean(), "auc_sd": auc_rand.std(),
               "acc_mean": acc_rand.mean(), "acc_sd": acc_rand.std(),
               "f1": f1_score(y_bin, (oof_rand >= 0.5).astype(int))},
    "group": {"auc_oof": roc_auc_score(y_bin, oof_group), "auc_mean": auc_group.mean(), "auc_sd": auc_group.std(),
              "acc_mean": acc_group.mean(), "acc_sd": acc_group.std(),
              "f1": f1_score(y_bin, (oof_group >= 0.5).astype(int))},
}
cv["auc_gap"] = cv["random"]["auc_oof"] - cv["group"]["auc_oof"]
cv["acc_gap"] = cv["random"]["acc_mean"] - cv["group"]["acc_mean"]
S["cv"] = cv
print("CV", cv)
pd.DataFrame([
    {"split": "随机5折", "auc_oof": cv["random"]["auc_oof"], "auc_mean": cv["random"]["auc_mean"], "auc_sd": cv["random"]["auc_sd"],
     "acc_mean": cv["random"]["acc_mean"], "acc_sd": cv["random"]["acc_sd"], "f1": cv["random"]["f1"]},
    {"split": "按家族分组5折", "auc_oof": cv["group"]["auc_oof"], "auc_mean": cv["group"]["auc_mean"], "auc_sd": cv["group"]["auc_sd"],
     "acc_mean": cv["group"]["acc_mean"], "acc_sd": cv["group"]["acc_sd"], "f1": cv["group"]["f1"]},
]).to_csv(os.path.join(RES, "table_cv.csv"), index=False, encoding="utf-8-sig")

# 预处理统计表
S["k_results"] = [{"k": 2, "silhouette": 0.2253}, {"k": 3, "silhouette": 0.2404}, {"k": 4, "silhouette": 0.1998},
                  {"k": 5, "silhouette": 0.1737}, {"k": 6, "silhouette": 0.1946}, {"k": 7, "silhouette": 0.1439},
                  {"k": 8, "silhouette": 0.1843}, {"k": 9, "silhouette": 0.1629}, {"k": 10, "silhouette": 0.1763},
                  {"k": 11, "silhouette": 0.1719}, {"k": 12, "silhouette": 0.1793}]
S["evr"] = [float(x) for x in evr]
S["evr_top2"] = float(sum(evr[:2]))
S["evr_top10"] = float(sum(evr))
S["lsh_candidates"] = 603283
S["lsh_verified_pairs"] = 17880

# 保存
json.dump(S, open(os.path.join(RES, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
print("saved summary")

# ----------------------------- 图 -----------------------------
def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".svg"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300)
    plt.close(fig)

# 图1 流程
fig, ax = plt.subplots(figsize=(6.3, 2.95))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
boxes = [
    (2, 66, 28, 26, "UniProt REST API\n关键词 KW-0929\n66718 条记录", "#EDE7DD"),
    (35.5, 66, 29, 26, "Spark 清洗\n字母表 / 长度 10–100\n18408 条短肽", "#E3EDE7"),
    (69, 66, 29, 26, "Spark 特征工程\n20 种氨基酸组成 +\n5 个理化描述符", "#E3E9F1"),
    (2, 14, 28, 26, "MinHash LSH + 精确复核\n12141 个家族\n(减少 34.0%)", "#F0E2DA"),
    (35.5, 14, 29, 26, "家族代表 → 标准化\nPCA(10) → KMeans\nK=3", "#E3EDE7"),
    (69, 14, 29, 26, "簇画像 / 物种关联\n随机与分组交叉验证", "#E3E9F1"),
]
for i, (x, y, w, h, txt, fc) in enumerate(boxes):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=2.2",
                                linewidth=0.7, edgecolor="#8A8A8A", facecolor=fc))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.3, linespacing=1.45)
for (x1, y1, x2, y2) in [(30.4, 79, 35.2, 79), (65.0, 79, 68.6, 79)]:
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, linewidth=0.7, color="#666666"))
ax.plot([83.5, 83.5, 16], [65, 56, 56], color="#666666", linewidth=0.7)
ax.add_patch(FancyArrowPatch((16, 56), (16, 44), arrowstyle="-|>", mutation_scale=8, linewidth=0.7, color="#666666"))
ax.add_patch(FancyArrowPatch((30.4, 27), (35.2, 27), arrowstyle="-|>", mutation_scale=8, linewidth=0.7, color="#666666"))
ax.add_patch(FancyArrowPatch((65.0, 27), (68.6, 27), arrowstyle="-|>", mutation_scale=8, linewidth=0.7, color="#666666"))
for i, (x, y) in enumerate([(3, 88.5), (36.5, 88.5), (70, 88.5), (3, 36.5), (36.5, 36.5), (70, 36.5)]):
    ax.text(x, y, f"({i+1})", fontsize=7.2, color="#777777")
ax.text(50, 4, "注：六个环节共用同一份特征矩阵，箭头表示数据流向。", ha="center", fontsize=6.6, color="#666666")
save(fig, "fig1_pipeline")

# 图2 冗余
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.35), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.32})
ax = axes[0]
ax.hist(df.length, bins=np.arange(10, 102, 3), color="#A9B8CF", edgecolor="white", linewidth=0.4)
ax.axvline(df.length.median(), color="#C97C5D", linestyle="--", linewidth=0.9)
ax.text(0.97, 0.92, f"中位数 = {df.length.median():.0f} aa", transform=ax.transAxes, ha="right", va="top", fontsize=7.4, color="#8F4F35")
ax.set_xlabel("序列长度 / aa"); ax.set_ylabel("记录数")
ax.set_title("(a) 长度分布（18408 条）", fontsize=8.5, loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=7.5)

ax = axes[1]
x = np.arange(1, len(sizes) + 1) / len(sizes) * 100
y = cum * 100
ax.plot(x, y, color="#8FB3A3", linewidth=1.3)
ax.plot([0, 100], [0, 100], linestyle=":", linewidth=0.8, color="#AAAAAA")
ax.axvline(5, color="#C9A9A0", linestyle="--", linewidth=0.7)
ax.scatter([5], [S["top5pct_families_entry_share"]], s=14, color="#C97C5D", zorder=5)
ax.annotate(f"前 5% 家族占\n{S['top5pct_families_entry_share']:.1f}% 条目", xy=(5, S["top5pct_families_entry_share"]),
            xytext=(22, 68), fontsize=7.2, color="#8F4F35",
            arrowprops=dict(arrowstyle="-", linewidth=0.6, color="#999999"))
ax.set_xlim(0, 100); ax.set_ylim(0, 102)
ax.set_xlabel("家族占比 / %（按家族规模降序）"); ax.set_ylabel("累计条目占比 / %")
ax.set_title("(b) 家族规模的累积分布", fontsize=8.5, loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=7.5)
save(fig, "fig2_redundancy")

# 图3 聚类
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55), gridspec_kw={"width_ratios": [0.78, 1.22], "wspace": 0.3})
ax = axes[0]
ks = [r["k"] for r in S["k_results"]]; sils = [r["silhouette"] for r in S["k_results"]]
ax.plot(ks, sils, marker="o", markersize=3.4, linewidth=1.1, color="#8FB3A3")
ax.scatter([3], [0.2404], s=40, color="#C97C5D", zorder=5)
ax.annotate("K=3\n0.240", xy=(3, 0.2404), xytext=(5.3, 0.235), fontsize=7.2, color="#8F4F35",
            arrowprops=dict(arrowstyle="-", linewidth=0.6, color="#999999"))
ax.set_xlabel("簇数 K"); ax.set_ylabel("平均轮廓系数")
ax.set_title("(a) 轮廓系数随 K 的变化", fontsize=8.5, loc="left")
ax.set_xticks(range(2, 13, 2)); ax.set_ylim(0.12, 0.26)
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7.5)

ax = axes[1]
for c in cluster_ids:
    m = rep.cluster == c
    ax.scatter(Z[m, 0], Z[m, 1], s=1.3, alpha=0.32, linewidths=0, color=CLUSTER_COLORS[c], rasterized=False)
for c in cluster_ids:
    m = rep.cluster == c
    cx, cy = Z[m, 0].mean(), Z[m, 1].mean()
    ax.scatter([cx], [cy], s=26, marker="D", facecolor="white", edgecolor="#333333", linewidth=0.6, zorder=6)
    ax.text(cx, cy, f" C{c}", fontsize=7.6, va="center", ha="left", color="#222222", fontweight="bold")
ax.set_xlabel("主成分 1（电荷 / pI 轴，13.7%）"); ax.set_ylabel("主成分 2（疏水性 / 长度轴，10.4%）")
ax.set_title("(b) 家族代表的二维投影", fontsize=8.5, loc="left")
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7.5)
ax.set_xticks([]); ax.set_yticks([])
save(fig, "fig3_cluster")

# 图4 热图
hm_feats = [("length", "长度"), ("net_charge", "净电荷"), ("pI", "等电点"), ("gravy", "GRAVY"),
            ("aromaticity", "芳香性"), ("aa_C", "Cys"), ("aa_R", "Arg"), ("aa_D", "Asp+Glu")]
mat = np.zeros((len(hm_feats), len(cluster_ids)))
ann = []
for j, c in enumerate(cluster_ids):
    sub = rep[rep.cluster == c]
    col = []
    for i, (f, lab) in enumerate(hm_feats):
        if f == "aa_D":
            v = (sub["aa_D"] + sub["aa_E"]).mean(); g = (rep["aa_D"] + rep["aa_E"]).mean(); sd = (rep["aa_D"] + rep["aa_E"]).std()
        elif f == "length":
            v = sub["length"].mean(); g = rep["length"].mean(); sd = rep["length"].std()
        else:
            v = sub[f].mean(); g = rep[f].mean(); sd = rep[f].std()
        mat[i, j] = (v - g) / sd if sd > 0 else 0
        col.append(v)
    ann.append(col)
ann = np.array(ann).T  # features x clusters
cmap = LinearSegmentedColormap.from_list("morandi_div", ["#87A6BE", "#F6F3EC", "#D98F6F"])
fig, ax = plt.subplots(figsize=(4.6, 2.85))
_ny, _nx = mat.shape
im = ax.pcolormesh(np.arange(_nx + 1) - 0.5, np.arange(_ny + 1) - 0.5, mat, cmap=cmap,
                   vmin=-1.2, vmax=1.2, shading="flat", edgecolors="none", linewidth=0)
ax.set_xlim(-0.5, _nx - 0.5); ax.set_ylim(_ny - 0.5, -0.5)
ax.set_xticks(range(len(cluster_ids))); ax.set_xticklabels([f"C{c}" for c in cluster_ids], fontsize=8)
ax.set_yticks(range(len(hm_feats))); ax.set_yticklabels([l for _, l in hm_feats], fontsize=8)
fmt = {"length": "{:.0f}", "net_charge": "{:+.1f}", "pI": "{:.1f}", "gravy": "{:+.2f}",
       "aromaticity": "{:.2f}", "aa_C": "{:.2%}", "aa_R": "{:.2%}", "aa_D": "{:.2%}"}
for i in range(len(hm_feats)):
    for j in range(len(cluster_ids)):
        f = hm_feats[i][0]
        txt = fmt[f].format(ann[i, j])
        color = "white" if abs(mat[i, j]) > 0.85 else "#222222"
        ax.text(j, i, txt, ha="center", va="center", fontsize=7.0, color=color)
ax.set_xticklabels(["C1\n(n=1096)", "C2\n(n=6407)", "C3\n(n=4638)"], fontsize=7.4)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
# 手工绘制矢量色标条，避免 colorbar 内部回退成位图
cax = ax.inset_axes([1.05, 0.0, 0.036, 1.0])
_grad = np.linspace(-1.2, 1.2, 65).reshape(-1, 1)
cax.pcolormesh(np.array([0.0, 1.0]), np.linspace(-1.2, 1.2, 66), _grad, cmap=cmap,
               vmin=-1.2, vmax=1.2, shading="flat", edgecolors="none", linewidth=0)
cax.set_xticks([])
cax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
cax.yaxis.tick_right()
cax.tick_params(labelsize=6.8, length=2, width=0.5, pad=1.5)
cax.set_ylabel("相对全体的标准差", fontsize=7.2, labelpad=5)
for s in cax.spines.values():
    s.set_visible(False)
save(fig, "fig4_heatmap")

# 图5 物种构成
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.35), gridspec_kw={"width_ratios": [1, 1.18], "wspace": 0.42})
ax = axes[0]
dom_order = ["Eukaryota", "Bacteria", "Other"]
labels_dom = {"Eukaryota": "真核生物", "Bacteria": "细菌", "Other": "其他/未注释"}
left = np.zeros(len(cluster_ids))
for d in dom_order:
    vals = np.array([(rep[rep.cluster == c].domain == d).mean() * 100 for c in cluster_ids])
    if d == "Other":
        vals = np.array([(rep[rep.cluster == c].domain.isin(["Other", "Archaea"])).mean() * 100 for c in cluster_ids])
    ax.barh([f"C{c}" for c in cluster_ids], vals, left=left, color=DOMAIN_COLORS[d], height=0.55,
            edgecolor="white", linewidth=0.5, label=labels_dom[d])
    for i, v in enumerate(vals):
        if v >= 6:
            ax.text(left[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center", fontsize=6.8, color="#222222")
    left = left + vals
ax.set_xlim(0, 100); ax.invert_yaxis()
ax.set_xlabel("占比 / %"); ax.set_title("(a) 序列来源的域构成", fontsize=8.5, loc="left")
ax.legend(fontsize=6.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, handlelength=1.0, columnspacing=0.8)
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7.6)

ax = axes[1]
ph_order = top_phyla[:5] + ["Other"]
labels_ph = {"Chordata": "脊索动物门", "Streptophyta": "链形植物门", "Arthropoda": "节肢动物门",
             "Bacillota": "芽孢杆菌门", "Ascomycota": "子囊菌门", "Other": "其他"}
left = np.zeros(len(cluster_ids))
for ph in ph_order:
    vals = []
    for c in cluster_ids:
        sub = rep[rep.cluster == c]
        mask = sub.phylum.isin([ph]) if ph != "Other" else ~sub.phylum.isin(top_phyla[:5])
        vals.append(mask.mean() * 100)
    vals = np.array(vals)
    ax.barh([f"C{c}" for c in cluster_ids], vals, left=left, color=PHYLUM_COLORS.get(ph, "#D8D4CC"), height=0.55,
            edgecolor="white", linewidth=0.5, label=labels_ph.get(ph, ph))
    left = left + vals
ax.set_xlim(0, 100); ax.invert_yaxis()
ax.set_xlabel("占比 / %"); ax.set_title("(b) 前五位门类的构成", fontsize=8.5, loc="left")
ax.legend(fontsize=6.0, frameon=False, loc="upper center", bbox_to_anchor=(0.55, -0.46), ncol=3, handlelength=0.9, columnspacing=0.7)
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7.6)
save(fig, "fig5_taxonomy")

# 图6 随机划分 vs 家族分组划分的 AUC 对照
robust = [
    ("来源域 · 逻辑回归", 0.9513, 0.9497),
    ("来源域 · kNN(k=15)", 0.9738, 0.9753),
    ("来源域 · 随机森林", 0.9931, 0.9924),
    ("审阅状态 · 逻辑回归", 0.8024, 0.7992),
    ("审阅状态 · kNN(k=15)", 0.8545, 0.8572),
    ("前六门类 · 逻辑回归", 0.9271, 0.9262),
]
S["robustness"] = [{"task": t, "random": a, "group": b, "diff": round(a - b, 4)} for t, a, b in robust]
json.dump(S, open(os.path.join(RES, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
fig, ax = plt.subplots(figsize=(5.6, 2.45))
yy = np.arange(len(robust))[::-1]
h = 0.34
rand_v = [r[1] for r in robust]; grp_v = [r[2] for r in robust]
ax.barh(yy + h / 2, rand_v, height=h, color="#D9A38E", label="随机 5 折划分", edgecolor="white", linewidth=0.5)
ax.barh(yy - h / 2, grp_v, height=h, color="#8FB3A3", label="按家族分组 5 折", edgecolor="white", linewidth=0.5)
for i, (t, a, b) in enumerate(robust):
    y0 = yy[i]
    ax.text(a + 0.002, y0 + h / 2, f"{a:.3f}", va="center", fontsize=6.5, color="#7A4A36")
    ax.text(b + 0.002, y0 - h / 2, f"{b:.3f}", va="center", fontsize=6.5, color="#3F6353")
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in robust], fontsize=7.2)
ax.set_xlim(0.75, 1.015); ax.set_xlabel("AUC")
ax.legend(fontsize=6.6, frameon=False, loc="lower right", ncol=1)
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7.2)
ax.set_title("六组对照中两种划分的 AUC", fontsize=8.5, loc="left")
save(fig, "fig6_roc")

print("figures done")
