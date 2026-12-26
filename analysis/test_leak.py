# -*- coding: utf-8 -*-
"""
近重复对分类评估的影响：随机5折与按家族分组5折的AUC对照。
输入: results/entries.csv, results/features.csv
输出: results/table_robust.csv
"""
import os, sys, warnings
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

RES = os.environ.get("AMP_RESULTS", os.path.join(BASE, "results"))

entries = pd.read_csv(os.path.join(RES, "entries.csv"))
feats = pd.read_csv(os.path.join(RES, "features.csv"))
df = entries.merge(feats, on="entry", how="left")
feat_cols = [c for c in feats.columns if c != "entry"]
X_all = StandardScaler().fit_transform(df[feat_cols].values.astype(float))


def cv_auc(factory, X, y, groups, splitter):
    oof = np.zeros(len(y), dtype=float)
    for tr, te in splitter.split(X, y, groups):
        model = factory()
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def cv_macro_auc(X, y, groups, n_class, splitter):
    oof = np.zeros((len(y), n_class), dtype=float)
    for tr, te in splitter.split(X, y, groups):
        model = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
        model.fit(X[tr], y[tr])
        prob = model.predict_proba(X[te])
        for j, c in enumerate(model.classes_):
            oof[te, c] = prob[:, j]
    y_bin = label_binarize(y, classes=list(range(n_class)))
    return roc_auc_score(y_bin, oof, average="macro")


def two_splits(y, groups):
    return [
        ("随机5折", StratifiedKFold(n_splits=5, shuffle=True, random_state=42)),
        ("按家族分组5折", StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)),
    ]


rows = []

# 1) 来源域：真核 vs 细菌（二分类）
mask = df.domain.isin(["Eukaryota", "Bacteria"]).values
sub = df.loc[mask].reset_index(drop=True)
X = X_all[mask]
y = (sub.domain == "Bacteria").astype(int).values
groups = sub.family.values
for model_name, factory in [
    ("逻辑回归", lambda: LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)),
    ("k近邻(k=15)", lambda: KNeighborsClassifier(n_neighbors=15, weights="distance")),
    ("随机森林(200棵)", lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
]:
    vals = [cv_auc(factory, X, y, groups, sp) for _, sp in two_splits(y, groups)]
    rows.append({"task": "来源域", "model": model_name, "random": vals[0], "group": vals[1], "diff": vals[0] - vals[1]})

# 2) 审阅状态（二分类）
sub = df.reset_index(drop=True)
X = X_all
y = (sub.reviewed == "reviewed").astype(int).values
groups = sub.family.values
for model_name, factory in [
    ("逻辑回归", lambda: LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)),
    ("k近邻(k=15)", lambda: KNeighborsClassifier(n_neighbors=15, weights="distance")),
]:
    vals = [cv_auc(factory, X, y, groups, sp) for _, sp in two_splits(y, groups)]
    rows.append({"task": "审阅状态", "model": model_name, "random": vals[0], "group": vals[1], "diff": vals[0] - vals[1]})

# 3) 出现次数前六的门类（多分类，宏平均AUC）
top6 = df.phylum.value_counts().head(6).index.tolist()
sub = df[df.phylum.isin(top6)].reset_index(drop=True)
mask = df.phylum.isin(top6).values
X = X_all[mask]
y = sub.phylum.map({c: i for i, c in enumerate(top6)}).values.astype(int)
groups = sub.family.values
vals = [cv_macro_auc(X, y, groups, len(top6), sp) for _, sp in two_splits(y, groups)]
rows.append({"task": "前六门类", "model": "逻辑回归", "random": vals[0], "group": vals[1], "diff": vals[0] - vals[1]})

out = pd.DataFrame(rows)
out["random"] = out["random"].round(4)
out["group"] = out["group"].round(4)
out["diff"] = (out["random"] - out["group"]).round(4)
out.to_csv(os.path.join(RES, "table_robust.csv"), index=False, encoding="utf-8-sig")
print(out.to_string(index=False))
