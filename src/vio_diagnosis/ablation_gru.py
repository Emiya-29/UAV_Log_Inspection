# -*- coding: utf-8 -*-
"""
消融实验: GBDT (手工特征) vs GRU (原始时序信号)
================================================
动机
----
VIO 轨迹是时间序列, 直觉上 LSTM/GRU 等序列模型可以端到端学到退化的时序模式。
本脚本在 **完全相同的分组交叉验证协议** 下对照两种建模路线:

  A. GBDT + 29 维手工统计特征 (现有方案, features.py)
  B. GRU  + 8 通道逐帧信号 (与手工特征相同的"原料", 不做人工聚合)

两者用同一批轨迹、同一标签 (文件名 ATE → log)、同一 GroupKFold(bag) 划分,
评价指标一致 (MAE / RMSE / Spearman / 分级一致率), 确保公平。

用法::
    python src/vio_diagnosis/ablation_gru.py [--data data] [--epochs 40] [--hidden 48]

结论 (n=136, 8 折按飞行序列分组):
    见运行末尾打印的对照表; 详细结果存 results/ablation_gbdt_vs_gru.csv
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
from vio_diagnosis.features import frame_signals  # noqa: E402
from vio_diagnosis.health_model import HealthModel, ate_to_health_score  # noqa: E402
from vio_diagnosis.train import build_dataset, attach_bags  # noqa: E402
from vio_diagnosis.evaluate import _band, _ORDER  # noqa: E402

WIN = 256          # 训练窗口长度 (帧, ~25s @10Hz)
N_WIN_PRED = 10    # 预测时每条轨迹平均的窗口数


# ======================================================================
# 数据准备: 逐帧 8 通道信号 (与手工特征同原料, 定义在 features.py)
# ======================================================================
def build_sequences(records):
    """返回 (signals list, y_log array, groups array)"""
    xs, ys, gs = [], [], []
    for r in records:
        traj = load_trajectory(r["path"])
        xs.append(frame_signals(traj))
        ys.append(np.log(r["ate"]))
        gs.append(r["bag"])
    return xs, np.array(ys), np.array(gs)


# ======================================================================
# GRU 模型与训练
# ======================================================================
def train_gru_fold(xs_tr, y_tr, xs_val, y_val, xs_te,
                   hidden=48, epochs=40, batch=32, steps=40,
                   lr=1e-3, seed=0, device="cpu"):
    """训练一个 GRU 折; 返回测试序列的 log(ATE) 预测。
    窗口随机采样 = 数据增广; 早停看验证组损失。"""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # ---- 通道标准化/去重尾 (只用训练折统计, 防泄漏) ----
    all_tr = np.concatenate(xs_tr, axis=0)
    med = np.median(all_tr, axis=0)
    q99 = np.percentile(all_tr, 99, axis=0)
    q01 = np.percentile(all_tr, 1, axis=0)
    scale = np.maximum(q99 - q01, 1e-9)

    def prep(x):
        out = []
        for ch in range(x.shape[1]):
            v = x[:, ch]
            if ch in (1, 2, 3):                       # accel/jerk/ang: log1p 去重尾
                v = np.log1p(np.clip(v, 0, None))
            v = np.clip(v, q01[ch] - 5 * scale[ch], q99[ch] + 5 * scale[ch])
            out.append((v - med[ch]) / scale[ch])
        return np.stack(out, axis=1).astype(np.float32)

    xs_tr_p = [prep(x) for x in xs_tr]
    xs_val_p = [prep(x) for x in xs_val]
    xs_te_p = [prep(x) for x in xs_te]

    # ---- 模型: 1 层 GRU + 双向池化 (mean‖max) → MLP 头 ----
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(input_size=8, hidden_size=hidden, num_layers=1,
                              batch_first=True)
            self.drop = nn.Dropout(0.2)
            self.head = nn.Sequential(
                nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

        def forward(self, x):                       # x: (B, T, 8)
            h, _ = self.gru(x)                      # (B, T, H)
            pooled = torch.cat([h.mean(1), h.max(1).values], dim=1)
            return self.head(self.drop(pooled)).squeeze(-1)

    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.MSELoss()

    def sample_window(x):
        n = len(x)
        if n <= WIN:
            pad = np.repeat(x[-1:], WIN - n, axis=0)
            return np.concatenate([x, pad], axis=0)
        s = rng.integers(0, n - WIN)
        return x[s:s + WIN]

    def windows_pred(x):                            # 预测: 均匀取窗求均值
        n = len(x)
        if n <= WIN:
            pad = np.repeat(x[-1:], WIN - n, axis=0)
            wins = [np.concatenate([x, pad], axis=0)]
        else:
            idx = np.linspace(0, n - WIN, N_WIN_PRED).astype(int)
            wins = [x[i:i + WIN] for i in idx]
        with torch.no_grad():
            t = torch.tensor(np.stack(wins), device=device)
            return float(net(t).mean().item())

    best_val, best_state, patience = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        for _ in range(steps):
            idx = rng.integers(0, len(xs_tr_p), batch)
            batch_x = np.stack([sample_window(xs_tr_p[i]) for i in idx])
            batch_y = y_tr[idx].astype(np.float32)
            t_x = torch.tensor(batch_x, device=device)
            t_y = torch.tensor(batch_y, device=device)
            opt.zero_grad()
            loss = lossf(net(t_x), t_y)
            loss.backward()
            opt.step()
        # ---- 验证组早停 ----
        net.eval()
        preds = np.array([windows_pred(x) for x in xs_val_p])
        val = float(np.mean((preds - y_val) ** 2))
        if val < best_val - 1e-5:
            best_val, patience = val, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            patience += 1
            if patience >= 6:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return np.array([windows_pred(x) for x in xs_te_p]), best_val, ep + 1


# ======================================================================
# 指标 (与 train.grouped_cv 一致)
# ======================================================================
def metrics(ate_pred, ate_true):
    from scipy.stats import spearmanr
    mae = float(np.mean(np.abs(ate_pred - ate_true)))
    rmse = float(np.sqrt(np.mean((ate_pred - ate_true) ** 2)))
    rho = float(spearmanr(ate_pred, ate_true).statistic)
    bp = [ _band(ate_to_health_score(a)) for a in ate_pred]
    bt = [ _band(ate_to_health_score(a)) for a in ate_true]
    exact = float(np.mean([p == t for p, t in zip(bp, bt)]))
    adj = float(np.mean([abs(_ORDER[p] - _ORDER[t]) <= 1 for p, t in zip(bp, bt)]))
    return dict(mae=mae, rmse=rmse, spearman=rho,
                band_exact=exact, band_adjacent=adj)


# ======================================================================
# 主流程
# ======================================================================
def run(data_dir="data", hidden=48, epochs=40, seed=0):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    records, _ = build_dataset(data_dir, verbose=True)
    records = attach_bags(records)
    labeled = [r for r in records
               if r["ate"] is not None
               and all(np.isfinite(v) for v in r["feats"].values())]
    print(f"[数据] 带标签样本 {len(labeled)}; 设备: {device}")

    from sklearn.model_selection import GroupKFold
    feature_names = sorted(labeled[0]["feats"].keys())
    X = np.array([[r["feats"][k] for k in feature_names] for r in labeled])
    y = np.log(np.array([r["ate"] for r in labeled]))
    groups = np.array([r["bag"] for r in labeled])
    n_splits = min(len(np.unique(groups)), 8)

    xs, y_arr, g_arr = build_sequences(labeled)

    gkf = GroupKFold(n_splits=n_splits)
    pred_gbdt = np.full(len(y), np.nan)
    pred_gru = np.full(len(y), np.nan)
    fold_info = []

    for k, (tr, te) in enumerate(gkf.split(X, y, groups)):
        # ---- A. GBDT (手工特征) ----
        pred_gbdt[te] = HealthModel().fit(X[tr], y[tr], feature_names).predict_log_ate(X[te])

        # ---- B. GRU (逐帧信号) ----
        # 训练折内部再留一个组做早停验证 (不触碰测试折)
        tr_groups = np.unique(groups[tr])
        val_g = tr_groups[k % len(tr_groups)]
        val_idx = tr[groups[tr] == val_g]
        fit_idx = tr[groups[tr] != val_g]
        p, best_val, ep = train_gru_fold(
            [xs[i] for i in fit_idx], y[fit_idx],
            [xs[i] for i in val_idx], y[val_idx],
            [xs[i] for i in te],
            hidden=hidden, epochs=epochs, seed=seed + k, device=device)
        pred_gru[te] = p
        fold_info.append((k, len(te), best_val, ep))
        print(f"  fold {k}: n_test={len(te):3d}  GRU val_mse={best_val:.4f} "
              f"(epoch {ep})  GBDT_done")

    ok = ~np.isnan(pred_gbdt)
    m_g = metrics(np.exp(pred_gbdt[ok]), np.exp(y[ok]))
    m_r = metrics(np.exp(pred_gru[ok]), np.exp(y[ok]))

    # ---- 对照表 ----
    print("\n" + "=" * 72)
    print(f"消融对照 ({n_splits} 折 GroupKFold·按飞行序列分组, n={ok.sum()}, seed={seed})")
    print("=" * 72)
    print(f"{'':22s}{'MAE(m)':>8s}{'RMSE(m)':>9s}{'Spearman':>10s}"
          f"{'分级准':>8s}{'分级±1':>8s}")
    print(f"{'A. GBDT + 29维手工特征':<22s}{m_g['mae']:8.4f}{m_g['rmse']:9.4f}"
          f"{m_g['spearman']:10.3f}{m_g['band_exact']*100:7.0f}%{m_g['band_adjacent']*100:7.0f}%")
    print(f"{'B. GRU + 8通道逐帧信号':<22s}{m_r['mae']:8.4f}{m_r['rmse']:9.4f}"
          f"{m_r['spearman']:10.3f}{m_r['band_exact']*100:7.0f}%{m_r['band_adjacent']*100:7.0f}%")

    # ---- 保存明细 ----
    import pandas as pd
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(dict(
        scene=[r["meta"]["scene"] for r in labeled],
        file=[os.path.basename(r["path"]) for r in labeled],
        ate_true=np.exp(y), ate_gbdt=np.exp(pred_gbdt), ate_gru=np.exp(pred_gru),
        err_gbdt=np.exp(pred_gbdt) - np.exp(y), err_gru=np.exp(pred_gru) - np.exp(y),
    ))
    out_csv = "results/ablation_gbdt_vs_gru.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    summary_md = (
        f"# 消融实验: GBDT (手工特征) vs GRU (逐帧时序)\n\n"
        f"- 协议: GroupKFold {n_splits} 折, 按飞行序列 (bag) 分组, n={int(ok.sum())}, "
        f"标签 = log(文件名 ATE)\n"
        f"- A. GBDT: 29 维无真值手工特征 (400 棵深度 3)\n"
        f"- B. GRU: 8 通道逐帧信号 (同原料不聚合), 1 层 GRU hidden={hidden}, "
        f"窗口 {WIN} 帧随机采样增广, 早停 patience=6, torch={torch.__version__}, "
        f"device={device}\n\n"
        f"| 模型 | MAE (m) | RMSE (m) | Spearman | 分级准确 | 分级±1 |\n"
        f"|---|---|---|---|---|---|\n"
        f"| A. GBDT+手工特征 | {m_g['mae']:.4f} | {m_g['rmse']:.4f} | "
        f"{m_g['spearman']:.3f} | {m_g['band_exact']*100:.0f}% | {m_g['band_adjacent']*100:.0f}% |\n"
        f"| B. GRU+逐帧信号 | {m_r['mae']:.4f} | {m_r['rmse']:.4f} | "
        f"{m_r['spearman']:.3f} | {m_r['band_exact']*100:.0f}% | {m_r['band_adjacent']*100:.0f}% |\n"
    )
    with open("results/ablation_summary.md", "w", encoding="utf-8") as f:
        f.write(summary_md)
    print(f"\n[保存] 明细 → {out_csv}; 摘要 → results/ablation_summary.md")
    return m_g, m_r


def main():
    ap = argparse.ArgumentParser(description="GBDT vs GRU 消融实验")
    ap.add_argument("--data", default="data")
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.data, args.hidden, args.epochs, args.seed)


if __name__ == "__main__":
    main()
