# -*- coding: utf-8 -*-
"""
训练入口 (CLI)
==============
用法 (在仓库根目录)::

    python src/vio_diagnosis/train.py [--data data] [--out <model.pkl>]

流程:
    1. 扫描 data/<method>/<scene>/<ATE>.txt|csv;
    2. 逐文件提取无真值特征 (五类指标);
    3. 按 "bag" (scene × 飞行序列, 以时间戳起点聚类) 分组做 GroupKFold 交叉验证,
       防止同一飞行的不同方法版本泄漏到训练/测试两侧;
    4. 全量重训并保存模型 + 评估指标。

评估指标: 预测 ATE vs 真实 ATE 的 MAE / RMSE / Spearman ρ / 健康分级准确率。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# 允许 python src/vio_diagnosis/train.py 与 python -m vio_diagnosis.train 两种运行方式
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vio_diagnosis.traj_io import load_trajectory, parse_dataset_path, scan_dataset  # noqa: E402
from vio_diagnosis.features import extract_features  # noqa: E402
from vio_diagnosis.health_model import (HealthModel, ate_to_health_score,  # noqa: E402
                                        health_grade, MODEL_PATH)


# ======================================================================
# 数据集构建
# ======================================================================
def bag_key(meta: dict, t0: float) -> str:
    """分组键: 同一 scene + 同一原始飞行 (时间戳起点 5 分钟聚类)"""
    if not np.isfinite(t0):
        return f"{meta['scene']}_unknown"
    return f"{meta['scene']}_{int(t0 // 300)}"


def build_dataset(data_dir: str, verbose: bool = True):
    """返回 (records, skipped) —— records: 含特征/标签/分组的字典列表"""
    files = scan_dataset(data_dir)
    records, skipped = [], []
    for path in files:
        meta = parse_dataset_path(path)
        try:
            traj = load_trajectory(path)
        except Exception as e:
            skipped.append((path, f"读取失败: {e}"))
            continue
        if traj.raw_n < 100 or traj.duration < 10:
            skipped.append((path, f"样本过少 ({traj.raw_n} 帧 / {traj.duration:.1f}s)"))
            continue
        try:
            feats = extract_features(traj)
        except Exception as e:
            skipped.append((path, f"特征提取失败: {e}"))
            continue
        rec = dict(path=path, feats=feats, ate=meta["ate"], meta=meta)
        records.append(rec)
    if verbose:
        print(f"[数据] 可用轨迹 {len(records)} 条, 跳过 {len(skipped)} 条")
        for p, r in skipped:
            print(f"       - {os.path.relpath(p, data_dir)}: {r}")
    return records, skipped


def _abs_t0(rec_path: str) -> float:
    """读原始绝对时间戳首值, 用于 bag 分组 (同一次飞行的各方法输出起点相近)"""
    from vio_diagnosis.traj_io import load_raw
    try:
        return float(load_raw(rec_path)[0, 0])
    except Exception:
        return np.nan


def attach_bags(records):
    for r in records:
        t0 = _abs_t0(r["path"])
        r["bag"] = bag_key(r["meta"], t0)
    return records


# ======================================================================
# 评估
# ======================================================================
def grouped_cv(records, feature_names, n_splits=None, by="bag"):
    """GroupKFold 交叉验证: 返回每折与汇总指标"""
    from sklearn.model_selection import GroupKFold
    from scipy.stats import spearmanr

    X = np.array([[r["feats"][k] for k in feature_names] for r in records])
    y = np.log(np.array([r["ate"] for r in records]))
    groups = np.array([r[by] if by in r else r["meta"][by] for r in records])

    uniq = np.unique(groups)
    n_splits = n_splits or min(len(uniq), 8)
    if n_splits < 2:
        raise ValueError("分组数不足, 无法交叉验证")

    gkf = GroupKFold(n_splits=n_splits)
    preds = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, groups):
        m = HealthModel().fit(X[tr], y[tr], feature_names)
        preds[te] = m.predict_log_ate(X[te])

    ok = ~np.isnan(preds)
    ate_pred, ate_true = np.exp(preds[ok]), np.exp(y[ok])
    mae = float(np.mean(np.abs(ate_pred - ate_true)))
    rmse = float(np.sqrt(np.mean((ate_pred - ate_true) ** 2)))
    rho = float(spearmanr(ate_pred, ate_true).statistic) if ok.sum() > 2 else np.nan

    # 健康分级一致率 (相邻等级内算正确)
    def band(a):
        s = ate_to_health_score(a)
        for th, name, _ in [(75, "H", ""), (55, "G", ""), (40, "M", ""), (25, "D", "")]:
            if s >= th:
                return name
        return "C"
    bands_p = [band(a) for a in ate_pred]
    bands_t = [band(a) for a in ate_true]
    order = {"H": 0, "G": 1, "M": 2, "D": 3, "C": 4}
    adj_ok = sum(abs(order[p] - order[t]) <= 1 for p, t in zip(bands_p, bands_t)) / len(bands_t)

    # 基线 (预测训练中位数) 的 MAE, 展示模型技能
    dummy = np.array([np.median(np.exp(y[ok]))] * ok.sum())
    base_mae = float(np.mean(np.abs(dummy - ate_true)))

    return dict(n_splits=int(n_splits), n_groups=int(len(uniq)),
                mae=mae, rmse=rmse, spearman=rho, band_adjacent_acc=float(adj_ok),
                baseline_median_mae=base_mae,
                pred_vs_true=[(float(a), float(b)) for a, b in zip(ate_pred, ate_true)])


# ======================================================================
# 主流程
# ======================================================================
def train(data_dir: str = "data", out_path: str = MODEL_PATH, test_dir: str = None):
    records, _ = build_dataset(data_dir)
    records = attach_bags(records)
    labeled = [r for r in records if r["ate"] is not None]
    labeled = [r for r in labeled
               if all(np.isfinite(v) for v in r["feats"].values())]
    print(f"[标签] 带 ATE 标签且特征完整的样本: {len(labeled)}")

    feature_names = sorted(labeled[0]["feats"].keys())

    # ---- 交叉验证 (按 bag 分组) ----
    metrics_bag = grouped_cv(labeled, feature_names, by="bag")
    print("\n[CV|按飞行序列分组] "
          f"MAE={metrics_bag['mae']:.3f}m  RMSE={metrics_bag['rmse']:.3f}m  "
          f"Spearman={metrics_bag['spearman']:.3f}  分级±1准确率={metrics_bag['band_adjacent_acc']*100:.0f}%  "
          f"(基线MAE={metrics_bag['baseline_median_mae']:.3f}m)")

    # ---- 交叉验证 (按 method 分组, 检验跨方法泛化) ----
    try:
        metrics_method = grouped_cv(labeled, feature_names, by="method")
        print(f"[CV|按方法分组]     MAE={metrics_method['mae']:.3f}m  "
              f"Spearman={metrics_method['spearman']:.3f}  "
              f"分级±1准确率={metrics_method['band_adjacent_acc']*100:.0f}%")
    except ValueError as e:
        metrics_method = {"error": str(e)}
        print(f"[CV|按方法分组] 跳过: {e}")

    # ---- 全量训练 ----
    X = np.array([[r["feats"][k] for k in feature_names] for r in labeled])
    y = np.log(np.array([r["ate"] for r in labeled]))
    model = HealthModel().fit(X, y, feature_names)
    model._train_medians = np.median(X, axis=0)
    model.cv_metrics = {"by_bag": {k: v for k, v in metrics_bag.items() if k != "pred_vs_true"},
                        "by_method": {k: v for k, v in metrics_method.items() if k != "pred_vs_true"}}
    model.train_info = dict(n_train=len(labeled), data_dir=os.path.abspath(data_dir),
                            feature_names=feature_names)

    # ---- 独立测试集评估 (test/ 从未参与训练) ----
    if test_dir and os.path.isdir(test_dir):
        from vio_diagnosis.evaluate import evaluate_on, print_report
        print(f"\n[独立测试集] {test_dir}")
        try:
            m, df, skipped = evaluate_on(model, test_dir)
            print_report(m, df, skipped)
            model.test_metrics = m
        except Exception as e:
            print(f"  评估失败: {e}")

    model.save(out_path)
    print(f"\n[保存] 模型已保存 → {out_path}")

    # ---- 特征重要度 ----
    imp = sorted(zip(feature_names, model.model.feature_importances_),
                 key=lambda p: -p[1])
    from vio_diagnosis.features import FEATURE_DESC
    print("\n[特征重要度 Top10]")
    for name, v in imp[:10]:
        print(f"    {FEATURE_DESC.get(name, name):40s} {v:.3f}")

    return model, metrics_bag


def main():
    ap = argparse.ArgumentParser(description="训练 VIO 定位健康小模型")
    ap.add_argument("--data", default="data", help="数据目录 (默认 data/)")
    ap.add_argument("--out", default=MODEL_PATH, help="模型保存路径")
    ap.add_argument("--test-dir", default="test",
                    help="独立测试集目录 (训练后自动评估; 传空字符串跳过)")
    args = ap.parse_args()
    train(args.data, args.out, test_dir=args.test_dir or None)


if __name__ == "__main__":
    main()
