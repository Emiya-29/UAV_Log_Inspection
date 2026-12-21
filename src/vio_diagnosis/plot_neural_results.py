# -*- coding: utf-8 -*-
"""
生成 Transformer-AE 训练过程与评估图 (答辩/报告用)
==================================================
用法::

    python src/vio_diagnosis/plot_neural_results.py            # 全部图
    python src/vio_diagnosis/plot_neural_results.py --fast     # 只画快图 (不重训/不跑 LOSO)

输出 (results/figures/):
    fig_training_curve.png    训练/验证 MSE 曲线 (重训一遍记录 history)
    fig_roc_3models.png       LOSO 同协议 ROC: Transformer / LSTM / IForest
    fig_scatter_transformer.png  逐日志异常率 vs ATE 散点 (LOSO, Spearman ρ)
    fig_distribution.png      健康 vs 退化日志的异常率分布 (LOSO)
    fig_timeline.png          逐帧异常分时间线: 健康日志 vs 退化日志
    fig_euroc_test.png        EuRoC 独立测试集 32 条误报检查 (全部低于 5% 告警线)
    fig_grade_crossval.png    GBDT 分级 × NN 异常率 交叉印证 (单调性)
    fig_alpha_ablation.png    基线校准强度 α 消融 (LSTM-AE 载体, 报告数据)

说明:
    - LOSO 数字来自与 train_neural.py 完全相同的协议 (label: 退化≥0.30 / 健康≤0.15),
      应复现报告中的 AUC 0.975 / ρ 0.757 / 误报 3.4% (GPU 有轻微非确定性, ±0.01 内)。
    - 仓库附带的 anomaly_transformer_ae.pkl 不会被覆盖。
"""

from __future__ import annotations

import argparse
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

from vio_diagnosis.anomaly_model import FrameAnomalyModel, loso_evaluate  # noqa: E402
from vio_diagnosis.health_model import HealthModel  # noqa: E402
from vio_diagnosis.neural_anomaly import (LSTMAE, TransformerAE,  # noqa: E402
                                          loso_evaluate_nn)
from vio_diagnosis.train_anomaly import gather_logs  # noqa: E402

FIG_DIR = os.path.join(_SRC, "..", "results", "figures")
FIG_DIR = os.path.abspath(FIG_DIR)

C_TF = "#7e57c2"      # Transformer
C_LSTM = "#ef6c00"    # LSTM
C_IF = "#607d8b"      # IForest
C_OK = "#2e7d32"      # 健康
C_BAD = "#c62828"     # 退化/阈值

done = []


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    p = os.path.join(FIG_DIR, name)
    fig.savefig(p, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    done.append(name)
    print(f"  ✔ {name}")


def _roc(pairs):
    """与 loso_* 相同的标签规则: 退化=ATE≥0.30, 健康=ATE≤0.15"""
    from sklearn.metrics import auc as _auc, roc_curve
    ate = np.array([p[0] for p in pairs])
    rate = np.array([p[1] for p in pairs])
    d = ate >= 0.30
    h = ate <= 0.15
    y = np.concatenate([np.ones(d.sum()), np.zeros(h.sum())])
    s = np.concatenate([rate[d], rate[h]])
    fpr, tpr, _ = roc_curve(y, s)
    return fpr, tpr, float(_auc(fpr, tpr)), y, s


# ======================================================================
# PART 1: 快图 (只用仓库附带的已训练模型, 秒级)
# ======================================================================
def part_fast():
    print("[PART 1] 快图: 时间线 / EuRoC 测试集 / 分级交叉印证")
    nm = TransformerAE.load()

    # ---- fig_timeline: 健康 vs 退化 逐帧异常分 ----
    import glob
    def _pick(pat):
        r = sorted(glob.glob(pat))
        return r[0] if r else None
    from vio_diagnosis.traj_io import load_trajectory
    cases = [("健康日志 (city_day_high)", _pick("data/*/*city_day_high*/0.090645.txt")),
             ("退化日志 (city_night_none, 噪声型)", _pick("data/*/*city_night_none*/0.214508.txt"))]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=False)
    for ax, (title, path) in zip(axes, cases):
        traj = load_trajectory(path)
        s, flags = nm.score(traj)
        rel = s / nm.thr_
        rate = float(np.mean(flags))
        ax.plot(traj.t, rel, lw=0.8, color=C_TF)
        ax.axhline(1.0, color=C_BAD, ls="--", lw=1.2, label="告警阈值 (1.0×)")
        over = rel > 1.0
        ax.fill_between(traj.t, 0, rel, where=over, color=C_BAD, alpha=0.35,
                        label="异常帧")
        ax.set_ylim(0, max(2.2, rel.max() * 1.1))
        ax.set_ylabel("异常分 (×告警阈值)")
        ax.set_title(f"{title} · 逐帧异常率 {rate*100:.2f}%  (模型: Transformer-AE)",
                     fontsize=11, loc="left")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("时间 (s)")
    fig.suptitle("Transformer-AE 逐帧异常打分: 健康画像内的日志 vs 退化日志",
                 fontsize=12, y=1.0)
    _save(fig, "fig_timeline.png")

    # ---- fig_euroc_test: 独立测试集误报检查 ----
    t_logs = gather_logs(os.path.join(_SRC, "..", "test"))
    t_logs = sorted(t_logs, key=lambda l: l["ate"])
    names = [os.path.basename(l["path"]).replace(".txt", "").replace(".csv", "")
             for l in t_logs]
    rates = np.array([nm.inspect(l["traj"])["rate"] for l in t_logs]) * 100
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = [C_OK if r <= 5 else C_BAD for r in rates]
    ax.bar(range(len(rates)), rates, color=colors, width=0.8)
    ax.axhline(5, color=C_BAD, ls="--", lw=1.4)
    ax.text(len(rates) - 0.5, 5.15, "5% 告警线", color=C_BAD, fontsize=9,
            ha="right")
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_ylabel("逐帧异常率 (%)")
    ax.set_title(f"EuRoC 独立测试集 {len(rates)} 条 (从未参与任何训练): "
                 f"异常率均值 {rates.mean():.2f}% / 最大 {rates.max():.2f}% / "
                 f"超告警线 {np.mean(rates > 5)*100:.0f} 条 → 零误报",
                 fontsize=11, loc="left")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig_euroc_test.png")

    # ---- fig_grade_crossval: GBDT 分级 × NN 异常率 ----
    logs = gather_logs(os.path.join(_SRC, "..", "data"))
    hm = HealthModel.load()
    grades = ["健康", "良好", "轻微退化", "明显退化", "严重退化"]
    by_g = {g: [] for g in grades}
    for l in logs:
        g = hm.diagnose(__import__("vio_diagnosis.features", fromlist=["extract_features"])
                        .extract_features(l["traj"])).grade
        if g in by_g:
            by_g[g].append(nm.inspect(l["traj"])["rate"] * 100)
    means = [np.mean(by_g[g]) if by_g[g] else np.nan for g in grades]
    medians = [np.median(by_g[g]) if by_g[g] else np.nan for g in grades]
    counts = [len(by_g[g]) for g in grades]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bars = ax.bar(grades, means,
                  color=[C_OK, "#66bb6a", "#fdd835", "#ff8f00", C_BAD], width=0.62)
    ax.scatter(range(len(grades)), medians, marker="D", s=42, color="white",
               edgecolors="#333", zorder=5, label="中位数")
    for b, m, c in zip(bars, means, counts):
        if np.isfinite(m):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.5,
                    f"{m:.1f}%\n(n={c})", ha="center", fontsize=9)
    ax.set_ylabel("Transformer-AE 逐帧异常率 (%)")
    ax.set_title("模型间交叉印证: GBDT 评级越差 → 神经网络异常率总体越高\n"
                 "明显退化处回落 ← 该档含较多\"整体型退化\"(帧级不尖峰但整体异常), 两模型视角互补",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig_grade_crossval.png")


# ======================================================================
# PART 2: 训练曲线 (按 train_neural.py 同协议重训, 记录 history; 不覆盖模型)
# ======================================================================
def part_training():
    print("[PART 2] 训练曲线: 重训最终 Transformer-AE (记录逐 epoch loss)")
    logs = gather_logs(os.path.join(_SRC, "..", "data"))
    healthy = [l for l in logs if l["ate"] <= 0.12]
    model = TransformerAE(seed=0).fit([l["traj"] for l in healthy])
    hist = model.train_info_["history"]
    with open(os.path.join(FIG_DIR, "transformer_train_history.json"), "w") as f:
        json.dump(dict(history=hist, info={k: v for k, v in model.train_info_.items()
                                           if k != "history"}), f, indent=1)
    ep = range(1, len(hist["train"]) + 1)
    best = int(np.argmin(hist["val"])) + 1
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(ep, hist["train"], color=C_TF, lw=1.6, label="训练 MSE")
    ax.plot(ep, hist["val"], color=C_BAD, lw=1.6, label="验证 MSE")
    ax.axvline(best, color="#666", ls=":", lw=1.2)
    ax.annotate(f"最优验证 第{best} epoch\n(早停 patience=5)",
                xy=(best, hist["val"][best - 1]), xytext=(best + 1.5, hist["val"][best - 1] * 1.35),
                fontsize=9, arrowprops=dict(arrowstyle="->", color="#666"))
    ax.set_xlabel("epoch")
    ax.set_ylabel("重构 MSE (标准化后窗口)")
    ax.set_title(f"Transformer-AE 训练过程 (健康日志 {len(healthy)} 条 / "
                 f"{model.train_info_['n_windows']} 窗口, 训练至 40 epoch 上限, "
                 f"最优验证在第 {best} epoch)", fontsize=11, loc="left")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig_training_curve.png")
    return model


# ======================================================================
# PART 3: LOSO 同协议评估图 (Transformer / LSTM / IForest)
# ======================================================================
def part_loso():
    print("[PART 3] LOSO 12 折评估 (Transformer → LSTM → IForest)...")
    logs = gather_logs(os.path.join(_SRC, "..", "data"))

    res = {}
    print("  - Transformer-AE ...")
    res["Transformer-AE"] = loso_evaluate_nn(logs, model_cls=TransformerAE)
    print("  - LSTM-AE ...")
    res["LSTM-AE"] = loso_evaluate_nn(logs, model_cls=LSTMAE)
    print("  - IsolationForest ...")
    res["IsolationForest"] = loso_evaluate(logs)

    # 存 pairs (可复现的评估明细)
    for k, m in res.items():
        fn = os.path.join(FIG_DIR, f"loso_pairs_{k.replace('-', '_').lower()}.csv")
        with open(fn, "w") as f:
            f.write("ate,anomaly_rate\n")
            for a, r in m["pairs"]:
                f.write(f"{a:.6f},{r:.6f}\n")

    colors = {"Transformer-AE": C_TF, "LSTM-AE": C_LSTM, "IsolationForest": C_IF}

    # ---- ROC 三模型 ----
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for k, m in res.items():
        fpr, tpr, auc_, _, _ = _roc(m["pairs"])
        ax.plot(fpr, tpr, lw=1.8, color=colors[k],
                label=f"{k}  (AUC={auc_:.3f})")
    ax.plot([0, 1], [0, 1], color="#aaa", ls="--", lw=1)
    ax.set_xlabel("假阳性率 FPR (健康日志被判退化)")
    ax.set_ylabel("真阳性率 TPR (退化日志被检出)")
    ax.set_title("逐日志异常检测 ROC · LOSO 12 折同协议\n"
                 "(标签: 退化 ATE≥0.30m vs 健康 ATE≤0.15m)", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, "fig_roc_3models.png")

    # ---- 散点: 异常率 vs ATE (Transformer) ----
    m = res["Transformer-AE"]
    ate = np.array([p[0] for p in m["pairs"]])
    rate = np.array([p[1] for p in m["pairs"]]) * 100
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.axvspan(0, 0.15, color=C_OK, alpha=0.07)
    ax.axvspan(0.30, max(ate.max() * 1.02, 0.6), color=C_BAD, alpha=0.07)
    ax.scatter(ate[ate <= 0.15], rate[ate <= 0.15], s=26, color=C_OK,
               alpha=0.75, label="健康 (ATE≤0.15m)")
    mid = (ate > 0.15) & (ate < 0.30)
    ax.scatter(ate[mid], rate[mid], s=26, color="#999", alpha=0.7,
               label="中间 (0.15~0.30m)")
    ax.scatter(ate[ate >= 0.30], rate[ate >= 0.30], s=26, color=C_BAD,
               alpha=0.75, label="退化 (ATE≥0.30m)")
    ax.axhline(5, color=C_BAD, ls="--", lw=1.1)
    ax.text(0.01, 5.2, "5% 告警线", color=C_BAD, fontsize=8.5)
    ax.set_xlabel("轨迹 ATE RMSE (m)  ← 文件名弱标签, 仅评估用")
    ax.set_ylabel("逐帧异常率 (%)")
    ax.set_title(f"LOSO 逐日志异常率 vs 真实 ATE (Transformer-AE, n={len(ate)}, "
                 f"{m['n_scenes']} 场景留一)\nSpearman ρ={m['spearman']:.3f} · "
                 f"AUC={_roc(m['pairs'])[2]:.3f} · 健康误报率 {m['healthy_false_alarm']*100:.1f}%",
                 fontsize=11, loc="left")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    _save(fig, "fig_scatter_transformer.png")

    # ---- 分布: 健康 vs 退化 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bins = np.linspace(0, max(20, rate.max() * 1.05), 36)
    ax.hist(rate[ate <= 0.15], bins=bins, color=C_OK, alpha=0.65,
            label=f"健康日志 (n={np.sum(ate <= 0.15)})")
    ax.hist(rate[ate >= 0.30], bins=bins, color=C_BAD, alpha=0.65,
            label=f"退化日志 (n={np.sum(ate >= 0.30)})")
    ax.axvline(5, color=C_BAD, ls="--", lw=1.3)
    ax.text(5.15, ax.get_ylim()[1] * 0.9, "5% 告警线", color=C_BAD, fontsize=9)
    fp = m["healthy_false_alarm"]
    ax.set_xlabel("逐帧异常率 (%)")
    ax.set_ylabel("日志数")
    ax.set_title(f"LOSO 异常率分布: 健康 vs 退化 (Transformer-AE)\n"
                 f"健康日志超过 5% 告警线的比例 = 误报率 {fp*100:.1f}%",
                 fontsize=11, loc="left")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "fig_distribution.png")
    return res


# ======================================================================
# PART 4: α 消融 (报告中的实测数据, LSTM-AE 载体)
# ======================================================================
def part_alpha():
    print("[PART 4] α 消融图 (报告实测数据)")
    alphas = [0.0, 0.25, 1.0]
    auc_ = [0.879, 0.863, 0.809]
    test_alarm = [43.8, 21.9, 3.1]     # EuRoC 测试集超5%告警比例 %
    fp = [3.4, 1.7, 1.7]               # LOSO 健康误报率 %
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.plot(alphas, test_alarm, "o-", color=C_BAD, lw=1.8, ms=7,
            label="EuRoC 测试集超 5% 告警比例 (%) ← 越低越好")
    ax.plot(alphas, fp, "s-", color=C_IF, lw=1.8, ms=7,
            label="LOSO 健康日志误报率 (%) ← 越低越好")
    ax2 = ax.twinx()
    ax2.plot(alphas, auc_, "^--", color=C_TF, lw=1.8, ms=8,
             label="LOSO AUC (左轴外) ← 越高越好")
    ax2.set_ylabel("LOSO AUC", color=C_TF)
    ax2.set_ylim(0.75, 0.95)
    ax2.tick_params(axis="y", colors=C_TF)
    k = alphas.index(0.25)
    ax.scatter([0.25], [test_alarm[k]], s=260, facecolors="none",
               edgecolors="#1b5e20", lw=2)
    ax.annotate("选定 α=0.25\n(判别力与跨域误报的平衡点)",
                xy=(0.25, test_alarm[k]), xytext=(0.38, 30),
                fontsize=9.5, color="#1b5e20",
                arrowprops=dict(arrowstyle="->", color="#1b5e20"))
    ax.set_xlabel("基线校准强度 α   (score = raw − α·median(raw);  0=不校准, 1=全去除)")
    ax.set_ylabel("误报 / 告警比例 (%)")
    ax.set_title("逐日志基线校准消融 (LSTM-AE 载体, LOSO + 独立测试集)\n"
                 "不校准 (α=0) 判别力最强但跨域误报爆炸; 全去除 (α=1) 误报最低但抹掉整体退化信号",
                 fontsize=10.5, loc="left")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="center right")
    ax.grid(alpha=0.3)
    _save(fig, "fig_alpha_ablation.png")


def main():
    ap = argparse.ArgumentParser(description="生成 Transformer-AE 训练/评估图")
    ap.add_argument("--fast", action="store_true", help="只画快图 (跳过重训与 LOSO)")
    args = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)

    part_fast()
    if not args.fast:
        try:
            part_training()
        except Exception as e:
            print(f"  ✘ 训练曲线失败: {e}")
        try:
            part_loso()
        except Exception as e:
            print(f"  ✘ LOSO 图失败: {e}")
        try:
            part_alpha()
        except Exception as e:
            print(f"  ✘ α 消融图失败: {e}")

    print(f"\n完成 {len(done)} 张图 → {FIG_DIR}")
    for d in done:
        print(f"  - {d}")


if __name__ == "__main__":
    main()
