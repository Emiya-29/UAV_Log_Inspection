# -*- coding: utf-8 -*-
"""
训练神经网络异常检测模型 (CLI)
==============================
用法::

    python src/vio_diagnosis/train_neural.py --arch lstm         # LSTM-AE
    python src/vio_diagnosis/train_neural.py --arch transformer  # Transformer-AE

流程 (两种骨干完全同协议, 互为对照):
    1. LOSO 按场景留一评估 (与 IsolationForest 完全同协议) —— 深度 vs 浅层对照;
    2. 全量健康日志重训 → 保存 anomaly_{lstm|transformer}_ae.pkl;
    3. 独立测试集 test/ 评估误报水平。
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

from vio_diagnosis.anomaly_model import HEALTHY_ATE  # noqa: E402
from vio_diagnosis.neural_anomaly import (LSTMAE, TransformerAE,  # noqa: E402
                                          loso_evaluate_nn)
from vio_diagnosis.train_anomaly import gather_logs  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="训练序列自编码器逐帧异常检测模型")
    ap.add_argument("--arch", choices=["lstm", "transformer"], default="lstm",
                    help="骨干网络: lstm (默认) / transformer")
    ap.add_argument("--data", default="data")
    ap.add_argument("--test-dir", default="test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model_cls = TransformerAE if args.arch == "transformer" else LSTMAE
    out = args.out or model_cls.MODEL_PATH

    logs = gather_logs(args.data)
    healthy = [l for l in logs if l["ate"] <= HEALTHY_ATE]
    print(f"[数据] {len(logs)} 条日志, 健康画像 {len(healthy)} 条 (ATE≤{HEALTHY_ATE}m)")
    print(f"[骨干] {model_cls.ARCH} (hidden={model_cls(seed=0).hidden}, z=16)")

    print("[LOSO] 按场景留一交叉验证 (训练 12 个折模型)...")
    m = loso_evaluate_nn(logs, model_cls=model_cls)
    print(f"[LOSO|{m['n_scenes']} 场景, n={m['n']}] "
          f"{model_cls.ARCH.upper()}-AE 异常率 vs ATE: Spearman ρ={m['spearman']:.3f}  "
          f"AUC(退化vs健康)={m['auc']:.3f}  "
          f"健康日志误报率={m['healthy_false_alarm']*100:.1f}%")

    # ---- 全量重训 + 保存 ----
    model = model_cls(seed=0).fit([l["traj"] for l in healthy])
    model.save(out)
    ti = model.train_info_
    print(f"[保存] {out}  ({ti['n_windows']} 窗口, {ti['epochs']} epochs, "
          f"val_mse={ti['val_mse']:.5f}, {ti['device']})")

    # ---- 独立测试集 ----
    if args.test_dir and os.path.isdir(args.test_dir):
        t_logs = gather_logs(args.test_dir)
        rates = np.array([model.inspect(l["traj"])["rate"] for l in t_logs])
        print(f"[独立测试集|{args.test_dir}] {len(t_logs)} 条: 异常率均值 "
              f"{rates.mean()*100:.2f}% / 最大 {rates.max()*100:.2f}% / "
              f"超5%阈值 {np.mean(rates > 0.05)*100:.0f}%")


if __name__ == "__main__":
    main()
