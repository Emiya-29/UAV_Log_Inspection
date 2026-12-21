# -*- coding: utf-8 -*-
"""
独立测试集评估 (CLI)
====================
对 **从未参与训练** 的新轨迹验证模型准确性::

    python src/vio_diagnosis/evaluate.py                     # 默认 test/ 目录
    python src/vio_diagnosis/evaluate.py --test-dir test \
        --model src/vio_diagnosis/models/vio_health_gbdt.pkl \
        --out test_report.csv

要求: 测试轨迹文件名即真实 ATE RMSE (米), 与训练集同一约定。
输出: 汇总指标 (MAE / RMSE / 偏差 / Spearman / 分级一致率 / 区间覆盖率)
      + 逐条明细表 (可存 CSV)。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# 允许 python src/vio_diagnosis/evaluate.py 与 python -m vio_diagnosis.evaluate
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vio_diagnosis.traj_io import load_trajectory, parse_dataset_path, scan_dataset  # noqa: E402
from vio_diagnosis.features import extract_features  # noqa: E402
from vio_diagnosis.health_model import (HealthModel, MODEL_PATH,  # noqa: E402
                                        ate_to_health_score, health_grade)


# ======================================================================
# 分级工具 (与 train.py 一致)
# ======================================================================
def _band(score: float) -> str:
    for th, name in [(75, "健康"), (55, "良好"), (40, "轻微退化"),
                     (25, "明显退化")]:
        if score >= th:
            return name
    return "严重退化"


_ORDER = {"健康": 0, "良好": 1, "轻微退化": 2, "明显退化": 3, "严重退化": 4}


# ======================================================================
# 评估核心 (被 CLI 与 UI 共用)
# ======================================================================
def evaluate_on(model: HealthModel, test_dir: str):
    """
    在独立测试目录上评估已训练模型。
    :return: (metrics_dict, detail_dataframe)
    """
    import pandas as pd

    files = scan_dataset(test_dir)
    rows, skipped = [], []
    for p in files:
        meta = parse_dataset_path(p)
        if meta["ate"] is None:
            skipped.append((p, "文件名无 ATE 标签"))
            continue
        try:
            traj = load_trajectory(p)
            if traj.raw_n < 100 or traj.duration < 10:
                raise ValueError(f"样本过少 ({traj.raw_n} 帧)")
            feats = extract_features(traj)
            rep = model.diagnose(feats)
        except Exception as e:  # 单条失败不影响整体评估
            skipped.append((p, f"{type(e).__name__}: {e}"))
            continue
        rows.append(dict(
            场景=meta["scene"], 文件=os.path.basename(p),
            真实ATE=meta["ate"], 预测ATE=rep.ate_pred,
            区间下界=rep.ate_pred_lo, 区间上界=rep.ate_pred_hi,
            误差=rep.ate_pred - meta["ate"],
            健康分=rep.score,
            预测分级=rep.grade,
            真实分级=health_grade(ate_to_health_score(meta["ate"]))[0],
        ))

    if not rows:
        raise RuntimeError(f"测试目录 {test_dir} 中没有可评估的带标签轨迹")

    df = pd.DataFrame(rows)
    ate_t = df["真实ATE"].to_numpy()
    ate_p = df["预测ATE"].to_numpy()

    mae = float(np.mean(np.abs(ate_p - ate_t)))
    rmse = float(np.sqrt(np.mean((ate_p - ate_t) ** 2)))
    bias = float(np.mean(ate_p - ate_t))

    # Spearman: 标签范围过窄时统计上不稳定, 一并报告标签范围供解读
    from scipy.stats import spearmanr
    rho = float(spearmanr(ate_p, ate_t).statistic) if len(ate_t) > 2 else float("nan")

    bands_p = df["预测分级"].map(_ORDER).to_numpy()
    bands_t = df["真实分级"].map(_ORDER).to_numpy()
    exact = float(np.mean(bands_p == bands_t))
    adjacent = float(np.mean(np.abs(bands_p - bands_t) <= 1))

    # 不确定度区间覆盖率: 真实 ATE 落在预测 [lo, hi] 内的比例
    cover = float(np.mean((ate_t >= df["区间下界"].to_numpy()) &
                          (ate_t <= df["区间上界"].to_numpy())))

    metrics = dict(
        n=int(len(df)), n_skipped=len(skipped),
        mae=mae, rmse=rmse, bias=bias, spearman=rho,
        band_exact_acc=exact, band_adjacent_acc=adjacent,
        interval_coverage=cover,
        ate_true_min=float(ate_t.min()), ate_true_max=float(ate_t.max()),
        pred_min=float(ate_p.min()), pred_max=float(ate_p.max()),
    )
    return metrics, df, skipped


# ======================================================================
# 报告打印
# ======================================================================
def print_report(metrics: dict, df, skipped):
    print(f"\n===== 独立测试集评估 (n={metrics['n']}"
          f"{', 跳过 ' + str(metrics['n_skipped']) + ' 条' if metrics['n_skipped'] else ''}) =====")
    print(f"  MAE            = {metrics['mae']:.4f} m   (平均绝对误差, 主指标)")
    print(f"  RMSE           = {metrics['rmse']:.4f} m")
    print(f"  平均偏差       = {metrics['bias']:+.4f} m   "
          f"({'预测偏高' if metrics['bias'] > 0 else '预测偏低'})")
    print(f"  Spearman ρ     = {metrics['spearman']:+.3f}"
          f"   (测试标签范围 {metrics['ate_true_min']:.3f}~{metrics['ate_true_max']:.3f} m)")
    print(f"  分级完全一致率 = {metrics['band_exact_acc']*100:.0f}%")
    print(f"  分级±1级一致率 = {metrics['band_adjacent_acc']*100:.0f}%")
    print(f"  区间覆盖率     = {metrics['interval_coverage']*100:.0f}%   "
          f"(真实 ATE 落在预测区间内的比例)")

    print("\n  逐条明细:")
    print(f"  {'场景':6s} {'真实ATE':>8s} {'预测ATE':>8s} {'误差':>8s} "
          f"{'健康分':>5s} {'预测分级':6s} {'真实分级':6s}")
    for _, r in df.iterrows():
        print(f"  {r['场景']:6s} {r['真实ATE']:8.4f} {r['预测ATE']:8.4f} "
              f"{r['误差']:+8.4f} {r['健康分']:5.0f} {r['预测分级']:6s} {r['真实分级']:6s}")

    if skipped:
        print("\n  跳过:")
        for p, why in skipped:
            print(f"   - {os.path.basename(p)}: {why}")


# ======================================================================
# CLI
# ======================================================================
def main():
    ap = argparse.ArgumentParser(description="在独立测试集上评估 VIO 健康模型")
    ap.add_argument("--test-dir", default="test", help="测试轨迹目录 (默认 test/)")
    ap.add_argument("--model", default=MODEL_PATH, help="已训练模型路径")
    ap.add_argument("--out", default=None, help="逐条明细 CSV 输出路径")
    args = ap.parse_args()

    model = HealthModel.load(args.model)
    print(f"[模型] {args.model}  (训练样本 {model.train_info.get('n_train', '?')})")
    metrics, df, skipped = evaluate_on(model, args.test_dir)
    print_report(metrics, df, skipped)

    if args.out:
        df.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"\n[保存] 明细表 → {args.out}")


if __name__ == "__main__":
    main()
