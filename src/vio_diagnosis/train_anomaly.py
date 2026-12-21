# -*- coding: utf-8 -*-
"""
训练逐帧日志异常检测模型 (CLI)
==============================
用法::

    python src/vio_diagnosis/train_anomaly.py [--data data] [--test-dir test]

流程:
    1. 扫描 data/ 提取逐帧信号, 挑出健康日志 (文件名 ATE ≤ 0.12);
    2. Leave-One-Scene-Out 评估: 每折用其他场景健康日志重训,
       检验"异常率"能否区分留出日志的好坏 (防泄漏协议与 GBDT 一致);
    3. 全量健康日志重训 → 保存 anomaly_iforest.pkl;
    4. 在独立测试集 test/ (从未参与训练) 上评估误报水平。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vio_diagnosis.traj_io import load_trajectory, parse_dataset_path, scan_dataset  # noqa: E402
from vio_diagnosis.anomaly_model import (FrameAnomalyModel, loso_evaluate,  # noqa: E402
                                         ANOMALY_MODEL_PATH, HEALTHY_ATE)


def gather_logs(data_dir: str) -> list:
    logs = []
    for p in scan_dataset(data_dir):
        meta = parse_dataset_path(p)
        if meta["ate"] is None:
            continue
        try:
            traj = load_trajectory(p)
        except Exception:
            continue
        if traj.raw_n < 100 or traj.duration < 10:
            continue
        logs.append(dict(path=p, scene=meta["scene"], ate=meta["ate"], traj=traj))
    return logs


def main():
    ap = argparse.ArgumentParser(description="训练 VIO 日志逐帧异常检测模型")
    ap.add_argument("--data", default="data")
    ap.add_argument("--test-dir", default="test")
    ap.add_argument("--out", default=ANOMALY_MODEL_PATH)
    args = ap.parse_args()

    logs = gather_logs(args.data)
    healthy = [l for l in logs if l["ate"] <= HEALTHY_ATE]
    print(f"[数据] {len(logs)} 条带标签日志, 其中健康 (ATE≤{HEALTHY_ATE}m) "
          f"{len(healthy)} 条 → 用于训练'正常画像'")

    # ---- LOSO 评估 (防泄漏) ----
    print("[LOSO] 按场景留一交叉验证中...")
    m = loso_evaluate(logs)
    print(f"[LOSO|{m['n_scenes']} 场景, n={m['n']}] "
          f"异常率 vs ATE: Spearman ρ={m['spearman']:.3f}  "
          f"AUC(退化vs健康)={m['auc']:.3f}  "
          f"健康日志误报率={m['healthy_false_alarm']*100:.1f}%")

    # ---- 全量重训 + 保存 ----
    model = FrameAnomalyModel().fit([l["traj"] for l in healthy])
    model.save(args.out)
    n_frames = model.train_info_["n_frames"]
    print(f"[保存] 模型 → {args.out}  (训练画像: {len(healthy)} 条健康日志 / {n_frames} 帧)")

    # ---- 独立测试集: 健康日志的误报水平 ----
    if args.test_dir and os.path.isdir(args.test_dir):
        t_logs = gather_logs(args.test_dir)
        rates = []
        for l in t_logs:
            rates.append(model.inspect(l["traj"])["rate"])
        rates = np.array(rates)
        print(f"[独立测试集|{args.test_dir}] {len(t_logs)} 条 (真实 ATE "
              f"{min(l['ate'] for l in t_logs):.3f}~{max(l['ate'] for l in t_logs):.3f} m)\n"
              f"        逐帧异常率: 均值 {rates.mean()*100:.2f}% / 最大 {rates.max()*100:.2f}% / "
              f"超5%阈值比例 {np.mean(rates > 0.05)*100:.0f}%  (越低越健康)")


if __name__ == "__main__":
    main()
