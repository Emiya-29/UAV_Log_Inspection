# -*- coding: utf-8 -*-
"""
模型容量扫描: "把模型做大" 有没有用?
====================================
在完全相同的防泄漏协议下扫描两个模型的容量超参数:

  A. IsolationForest (逐帧异常检测): 树数 × 子采样规模
     评估: LOSO 12 折 → AUC / Spearman / 健康日志误报率
  B. GBDT (健康评级): 树数 × 深度
     评估: 8 折 bag 分组 CV → MAE / Spearman

结论用于回答: 当前默认配置 (iForest 200×256, GBDT 400×depth3)
是否已在本数据量级的最优容量区间。

用法::
    python src/vio_diagnosis/capacity_scan.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vio_diagnosis.anomaly_model import FrameAnomalyModel, loso_evaluate  # noqa: E402
from vio_diagnosis.health_model import HealthModel, MODEL_PATH  # noqa: E402
from vio_diagnosis.train_anomaly import gather_logs  # noqa: E402
from vio_diagnosis.train import build_dataset, attach_bags  # noqa: E402


# ======================================================================
# A. IsolationForest 容量扫描
# ======================================================================
def scan_iforest():
    print("=" * 76)
    print("A. IsolationForest 容量扫描 (LOSO 12 折, n=136)")
    print("=" * 76)
    logs = gather_logs("data")
    grids = [
        dict(n_estimators=100, max_samples=256),
        dict(n_estimators=200, max_samples=256),    # ← 当前默认
        dict(n_estimators=500, max_samples=256),
        dict(n_estimators=1000, max_samples=256),
        dict(n_estimators=200, max_samples=1024),
        dict(n_estimators=200, max_samples=4096),
        dict(n_estimators=500, max_samples=4096),
        dict(n_estimators=1000, max_samples=4096),
    ]
    rows = []
    for kw in grids:
        t0 = time.perf_counter()
        m = loso_evaluate(logs, **kw)
        dt = time.perf_counter() - t0
        rows.append(dict(trees=kw["n_estimators"], samples=kw["max_samples"],
                         auc=m["auc"], spearman=m["spearman"],
                         fp=m["healthy_false_alarm"], secs=dt))
        print(f"  {kw['n_estimators']:5d} 棵 × ψ={kw['max_samples']:5d} → "
              f"AUC={m['auc']:.3f}  ρ={m['spearman']:+.3f}  "
              f"误报={m['healthy_false_alarm']*100:4.1f}%  ({dt:.0f}s)")
    return rows


# ======================================================================
# B. GBDT 容量扫描
# ======================================================================
def scan_gbdt():
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    from scipy.stats import spearmanr

    print("\n" + "=" * 76)
    print("B. GBDT 容量扫描 (8 折 bag 分组 CV, n=136)")
    print("=" * 76)
    records, _ = build_dataset("data", verbose=False)
    records = attach_bags(records)
    labeled = [r for r in records if r["ate"] is not None
               and all(np.isfinite(v) for v in r["feats"].values())]
    fn = sorted(labeled[0]["feats"].keys())
    X = np.array([[r["feats"][k] for k in fn] for r in labeled])
    y = np.log(np.array([r["ate"] for r in labeled]))
    groups = np.array([r["bag"] for r in labeled])
    gkf = GroupKFold(n_splits=8)
    splits = list(gkf.split(X, y, groups))

    rows = []
    for n_est in [200, 400, 800, 1600]:
        for depth in [3, 5, 7]:
            t0 = time.perf_counter()
            pred = np.full(len(y), np.nan)
            for tr, te in splits:
                gbr = GradientBoostingRegressor(
                    n_estimators=n_est, max_depth=depth, learning_rate=0.04,
                    subsample=0.9, min_samples_leaf=4, random_state=0).fit(X[tr], y[tr])
                pred[te] = gbr.predict(X[te])
            ok = ~np.isnan(pred)
            at, ap = np.exp(y[ok]), np.exp(pred[ok])
            mae = float(np.mean(np.abs(at - ap)))
            rho = float(spearmanr(ap, at).statistic)
            dt = time.perf_counter() - t0
            rows.append(dict(trees=n_est, depth=depth, mae=mae,
                             spearman=rho, secs=dt))
            mark = "  ← 当前默认" if (n_est == 400 and depth == 3) else ""
            print(f"  {n_est:5d} 棵 × depth={depth} → MAE={mae:.4f} m  "
                  f"ρ={rho:+.3f}  ({dt:.0f}s){mark}")
    return rows


# ======================================================================
# 主流程: 扫描 + 保存摘要
# ======================================================================
def main():
    if_rows = scan_iforest()
    gb_rows = scan_gbdt()

    os.makedirs("results", exist_ok=True)
    best_if = max(if_rows, key=lambda r: r["auc"])
    best_gb = min(gb_rows, key=lambda r: r["mae"])
    cur_if = [r for r in if_rows if r["trees"] == 200 and r["samples"] == 256][0]
    cur_gb = [r for r in gb_rows if r["trees"] == 400 and r["depth"] == 3][0]

    md = ["# 模型容量扫描: 更大的模型有没有用?", "",
          f"协议: IsolationForest = LOSO 12 折 (n=136); GBDT = 8 折 bag 分组 CV (n=136)。", "",
          "## A. IsolationForest", "",
          "| 树数 | 子采样 ψ | AUC | Spearman ρ | 健康误报率 | 单次扫描耗时 |",
          "|---|---|---|---|---|---|"]
    for r in if_rows:
        tag = " **(默认)**" if r is cur_if else ""
        md.append(f"| {r['trees']}{tag} | {r['samples']} | {r['auc']:.3f} | "
                  f"{r['spearman']:+.3f} | {r['fp']*100:.1f}% | {r['secs']:.0f}s |")
    md += ["", "## B. GBDT", "",
           "| 树数 | 深度 | MAE (m) | Spearman ρ | 耗时 |", "|---|---|---|---|---|"]
    for r in gb_rows:
        tag = " **(默认)**" if r is cur_gb else ""
        md.append(f"| {r['trees']}{tag} | {r['depth']} | {r['mae']:.4f} | "
                  f"{r['spearman']:+.3f} | {r['secs']:.0f}s |")
    md += ["", "## 结论", "",
           f"- iForest 最优配置: {best_if['trees']}棵×ψ{best_if['samples']} "
           f"(AUC {best_if['auc']:.3f}); 默认 200×256 为 {cur_if['auc']:.3f}, "
           f"差距 {abs(best_if['auc']-cur_if['auc']):.3f}",
           f"- GBDT 最优配置: {best_gb['trees']}棵×depth{best_gb['depth']} "
           f"(MAE {best_gb['mae']:.4f}); 默认 400×3 为 {cur_gb['mae']:.4f}, "
           f"差距 {abs(best_gb['mae']-cur_gb['mae']):.4f}"]
    with open("results/capacity_scan.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n[保存] results/capacity_scan.md")


if __name__ == "__main__":
    main()
