# -*- coding: utf-8 -*-
"""
生成无文字版图表 (答辩 PPT 用)
==============================
与 plot_neural_results.py 相同的数据, 但去掉标题/图例/图内标注等所有文字,
只保留横纵坐标轴标签与刻度 —— 注释统一写在 clean/图片注释.md。

用法::

    python src/vio_diagnosis/plot_neural_results_clean.py

数据来源 (不重跑 LOSO / 不重训):
    - loso_pairs_*.csv            (由 plot_neural_results.py 生成)
    - transformer_train_history.json
    - 仓库附带模型 (3 张快图需现场推理, ~4 分钟)
输出: results/figures/clean/fig_*.png
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP",
                                   "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from vio_diagnosis.health_model import HealthModel  # noqa: E402
from vio_diagnosis.neural_anomaly import TransformerAE  # noqa: E402
from vio_diagnosis.train_anomaly import gather_logs  # noqa: E402
from vio_diagnosis.traj_io import load_trajectory  # noqa: E402

ROOT = os.path.abspath(os.path.join(_SRC, ".."))
FIG_DIR = os.path.join(ROOT, "results", "figures")
OUT_DIR = os.path.join(FIG_DIR, "clean")

C_TF, C_LSTM, C_IF = "#7e57c2", "#ef6c00", "#607d8b"
C_OK, C_BAD = "#2e7d32", "#c62828"

done = []


def _save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, name), dpi=180,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    done.append(name)
    print(f"  ✔ {name}")


def _pairs(fn):
    rows = list(csv.reader(open(os.path.join(FIG_DIR, fn))))[1:]
    ate = np.array([float(r[0]) for r in rows])
    rate = np.array([float(r[1]) for r in rows]) * 100
    return ate, rate


def _roc(ate, rate):
    from sklearn.metrics import auc as _auc, roc_curve
    d, h = ate >= 0.30, ate <= 0.15
    y = np.r_[np.ones(d.sum()), np.zeros(h.sum())]
    s = np.r_[rate[d], rate[h]]
    fpr, tpr, _ = roc_curve(y, s)
    return fpr, tpr, float(_auc(fpr, tpr))


# 1 ── 训练曲线 (来自 history.json)
def fig1_training():
    d = json.load(open(os.path.join(FIG_DIR, "transformer_train_history.json")))
    hist = d["history"]
    ep = range(1, len(hist["train"]) + 1)
    best = int(np.argmin(hist["val"])) + 1
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(ep, hist["train"], color=C_TF, lw=1.6)
    ax.plot(ep, hist["val"], color=C_BAD, lw=1.6)
    ax.axvline(best, color="#666", ls=":", lw=1.2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("重构 MSE (标准化后窗口)")
    ax.grid(alpha=0.3)
    _save(fig, "fig1_training_curve.png")


# 2 ── 逐帧时间线 (健康 vs 退化)
def fig2_timeline(nm):
    def _pick(pat):
        r = sorted(glob.glob(pat))
        return r[0] if r else None
    cases = [_pick("data/*/*city_day_high*/0.090645.txt"),
             _pick("data/*/*city_night_none*/0.214508.txt")]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=False)
    for ax, path in zip(axes, cases):
        traj = load_trajectory(path)
        s, flags = nm.score(traj)
        rel = s / nm.thr_
        ax.plot(traj.t, rel, lw=0.8, color=C_TF)
        ax.axhline(1.0, color=C_BAD, ls="--", lw=1.2)
        ax.fill_between(traj.t, 0, rel, where=rel > 1.0, color=C_BAD, alpha=0.35)
        ax.set_ylim(0, max(2.2, rel.max() * 1.1))
        ax.set_ylabel("异常分 (×告警阈值)")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("时间 (s)")
    _save(fig, "fig2_timeline.png")


# 3 ── EuRoC 测试集逐条异常率
def fig3_euroc(nm):
    logs = sorted(gather_logs(os.path.join(ROOT, "test")), key=lambda l: l["ate"])
    rates = np.array([nm.inspect(l["traj"])["rate"] for l in logs]) * 100
    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.bar(range(len(rates)), rates,
           color=[C_OK if r <= 5 else C_BAD for r in rates], width=0.8)
    ax.axhline(5, color=C_BAD, ls="--", lw=1.4)
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels([os.path.basename(l["path"]).split(".")[0] for l in logs],
                       rotation=90, fontsize=6)
    ax.set_ylabel("逐帧异常率 (%)")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig3_euroc_test.png")


# 4 ── GBDT 分级 × NN 异常率
def fig4_grade(nm):
    from vio_diagnosis.features import extract_features
    hm = HealthModel.load()
    logs = gather_logs(os.path.join(ROOT, "data"))
    grades = ["健康", "良好", "轻微退化", "明显退化", "严重退化"]
    by_g = {g: [] for g in grades}
    for l in logs:
        g = hm.diagnose(extract_features(l["traj"])).grade
        if g in by_g:
            by_g[g].append(nm.inspect(l["traj"])["rate"] * 100)
    means = [np.mean(by_g[g]) if by_g[g] else np.nan for g in grades]
    medians = [np.median(by_g[g]) if by_g[g] else np.nan for g in grades]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(grades, means, color=[C_OK, "#66bb6a", "#fdd835", "#ff8f00", C_BAD],
           width=0.62)
    ax.scatter(range(len(grades)), medians, marker="D", s=42, color="white",
               edgecolors="#333", zorder=5)
    ax.set_ylabel("逐帧异常率 (%)")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig4_grade_crossval.png")


# 5 ── ROC 三模型
def fig5_roc():
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    for fn, c in [("loso_pairs_transformer_ae.csv", C_TF),
                  ("loso_pairs_lstm_ae.csv", C_LSTM),
                  ("loso_pairs_isolationforest.csv", C_IF)]:
        ate, rate = _pairs(fn)
        fpr, tpr, _ = _roc(ate, rate)
        ax.plot(fpr, tpr, lw=1.8, color=c)
    ax.plot([0, 1], [0, 1], color="#aaa", ls="--", lw=1)
    ax.set_xlabel("假阳性率 FPR")
    ax.set_ylabel("真阳性率 TPR")
    ax.grid(alpha=0.3)
    _save(fig, "fig5_roc_3models.png")


# 6 ── 散点: 异常率 vs ATE
def fig6_scatter():
    ate, rate = _pairs("loso_pairs_transformer_ae.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.axvspan(0, 0.15, color=C_OK, alpha=0.07)
    ax.axvspan(0.30, max(ate.max() * 1.02, 0.6), color=C_BAD, alpha=0.07)
    m = (ate > 0.15) & (ate < 0.30)
    ax.scatter(ate[ate <= 0.15], rate[ate <= 0.15], s=26, color=C_OK, alpha=0.75)
    ax.scatter(ate[m], rate[m], s=26, color="#999", alpha=0.7)
    ax.scatter(ate[ate >= 0.30], rate[ate >= 0.30], s=26, color=C_BAD, alpha=0.75)
    ax.axhline(5, color=C_BAD, ls="--", lw=1.1)
    ax.set_xlabel("轨迹 ATE RMSE (m)")
    ax.set_ylabel("逐帧异常率 (%)")
    ax.grid(alpha=0.3)
    _save(fig, "fig6_scatter.png")


# 7 ── 分布: 健康 vs 退化
def fig7_dist():
    ate, rate = _pairs("loso_pairs_transformer_ae.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    bins = np.linspace(0, max(20, rate.max() * 1.05), 36)
    ax.hist(rate[ate <= 0.15], bins=bins, color=C_OK, alpha=0.65)
    ax.hist(rate[ate >= 0.30], bins=bins, color=C_BAD, alpha=0.65)
    ax.axvline(5, color=C_BAD, ls="--", lw=1.3)
    ax.set_xlabel("逐帧异常率 (%)")
    ax.set_ylabel("日志数")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig7_distribution.png")


# 8 ── α 消融
def fig8_alpha():
    alphas = [0.0, 0.25, 1.0]
    auc_ = [0.879, 0.863, 0.809]
    test_alarm = [43.8, 21.9, 3.1]
    fp = [3.4, 1.7, 1.7]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(alphas, test_alarm, "o-", color=C_BAD, lw=1.8, ms=7)
    ax.plot(alphas, fp, "s-", color=C_IF, lw=1.8, ms=7)
    ax2 = ax.twinx()
    ax2.plot(alphas, auc_, "^--", color=C_TF, lw=1.8, ms=8)
    k = alphas.index(0.25)
    ax.scatter([0.25], [test_alarm[k]], s=260, facecolors="none",
               edgecolors="#1b5e20", lw=2)
    ax.set_xlabel("基线校准强度 α")
    ax.set_ylabel("误报 / 告警比例 (%)")
    ax2.set_ylabel("LOSO AUC", color=C_TF)
    ax2.set_ylim(0.75, 0.95)
    ax2.tick_params(axis="y", colors=C_TF)
    ax.grid(alpha=0.3)
    _save(fig, "fig8_alpha_ablation.png")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("[clean] 快图推理 (Transformer-AE 已训练模型)...")
    nm = TransformerAE.load()
    fig2_timeline(nm)
    fig3_euroc(nm)
    fig4_grade(nm)
    print("[clean] 数据图 (复用已保存的 LOSO/训练产物)...")
    fig1_training()
    fig5_roc()
    fig6_scatter()
    fig7_dist()
    fig8_alpha()
    print(f"\n完成 {len(done)} 张无文字图 → {OUT_DIR}")


if __name__ == "__main__":
    main()
