# -*- coding: utf-8 -*-
"""
巡检报告生成器 (周报)
====================
对应选题「日志巡检与周报生成」: 批量巡检日志后自动汇总生成 Markdown 巡检报告。

数据来源:
    - GBDT 健康评级模型   (整体: 健康分 / 预测 ATE / 分级)
    - IsolationForest 逐帧异常检测模型 (局部: 逐帧异常率 / 异常时段)
    - 规则退化定位        (退化时段数 / 主导原因)

用法 (CLI)::

    python src/vio_diagnosis/report.py --data data --out results/巡检报告.md
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vio_diagnosis.traj_io import load_trajectory, parse_dataset_path, scan_dataset  # noqa: E402
from vio_diagnosis.features import extract_features  # noqa: E402
from vio_diagnosis.health_model import HealthModel, MODEL_PATH  # noqa: E402
from vio_diagnosis.localize import DegradationLocalizer  # noqa: E402
from vio_diagnosis.anomaly_model import FrameAnomalyModel, ANOMALY_MODEL_PATH  # noqa: E402

# 巡检告警阈值: 逐帧异常率超过该值 → 列入异常日志
ANOMALY_RATE_ALARM = 0.05

ADVICE = {
    "严重退化": "立即排查: 定位输出不可信, 建议检查特征跟踪质量/IMU 标定/尺度初始化。",
    "明显退化": "尽快排查: 存在明显定位异常, 建议结合退化时段回放对应时间段的传感器数据。",
    "轻微退化": "观察运行: 局部指标异常, 建议缩短巡检周期并关注同类场景。",
    "良好": "正常运行: 无需处理。",
    "健康": "正常运行: 无需处理。",
}


# ======================================================================
# 批量巡检 (GBDT + 异常检测模型 + 退化定位), 供 CLI 与 UI 共用
# ======================================================================
def build_rows(paths) -> "pd.DataFrame":
    import pandas as pd

    try:
        hm = HealthModel.load(MODEL_PATH)
    except FileNotFoundError:
        hm = None
    try:
        am = FrameAnomalyModel.load(ANOMALY_MODEL_PATH)
    except FileNotFoundError:
        am = None
    try:
        # 注意: 本模块可能以脚本方式直接运行 (相对导入不可用), 用绝对导入
        from vio_diagnosis.neural_anomaly import TransformerAE
        nm = TransformerAE.load()
    except Exception:
        nm = None

    rows = []
    for p in paths:
        meta = parse_dataset_path(p)
        try:
            traj = load_trajectory(p)
            if traj.raw_n < 100 or traj.duration < 10:
                raise ValueError(f"样本过少 ({traj.raw_n} 帧)")
            rec = dict(方法=meta["method"], 场景=meta["scene"],
                       文件=os.path.basename(p))
            if hm is not None:
                rep = hm.diagnose(extract_features(traj))
                rec.update(健康分=round(rep.score, 1), 分级=rep.grade,
                           预测ATE=round(rep.ate_pred, 3))
            else:
                rec.update(健康分=np.nan, 分级="?", 预测ATE=np.nan)
            rec.update(真实ATE=meta["ate"] if meta["ate"] is not None else np.nan)
            loc = DegradationLocalizer(traj)
            rec.update(退化时段数=len(loc.segments()),
                       退化占比=round(loc.degradation_fraction(), 3),
                       时长s=round(traj.duration, 1), 轨迹长m=round(traj.path_length, 1))
            if am is not None:
                ins = am.inspect(traj)
                rec.update(巡检异常率=round(ins["rate"], 4), 异常时段数=ins["n_segs"])
            else:
                rec.update(巡检异常率=np.nan, 异常时段数=0)
            if nm is not None:
                ins_n = nm.inspect(traj)
                rec.update(NN异常率=round(ins_n["rate"], 4))
            else:
                rec.update(NN异常率=np.nan)
            rows.append(rec)
        except Exception as e:
            rows.append(dict(方法=meta["method"], 场景=meta["scene"],
                             文件=os.path.basename(p), 健康分=np.nan,
                             分级=f"读取失败: {e}", 预测ATE=np.nan, 真实ATE=np.nan,
                             退化时段数=0, 退化占比=np.nan, 时长s=np.nan,
                             轨迹长m=np.nan, 巡检异常率=np.nan, 异常时段数=0,
                             NN异常率=np.nan))
    return pd.DataFrame(rows)


# ======================================================================
# 报告渲染
# ======================================================================
def render_report(df, title: str = "无人机定位系统 (VIO) 运行日志巡检报告") -> str:
    """从批量巡检结果 DataFrame 生成 Markdown 巡检报告"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    n = len(df)
    n_ok = int((df["健康分"] >= 55).sum()) if "健康分" in df else 0
    n_warn = int(((df["健康分"] >= 25) & (df["健康分"] < 55)).sum()) if "健康分" in df else 0
    n_bad = int((df["健康分"] < 25).sum()) if "健康分" in df else 0
    mean_score = df["健康分"].mean() if "健康分" in df else float("nan")
    mean_ate = df["预测ATE"].mean() if "预测ATE" in df else float("nan")
    anom = df["巡检异常率"].dropna()
    n_alarm = int((anom > ANOMALY_RATE_ALARM).sum())
    nn = df["NN异常率"].dropna() if "NN异常率" in df else df.iloc[0:0]["巡检异常率"]
    n_alarm_nn = int((nn > ANOMALY_RATE_ALARM).sum()) if len(nn) else 0

    L = [f"# {title}", "",
         f"- **生成时间**: {now}",
         f"- **巡检范围**: {n} 条运行日志"
         + (f" ({df['方法'].nunique()} 个方法 / {df['场景'].nunique()} 个场景)"
            if "方法" in df else ""),
         "- **巡检工具**: UAV-Insight-Toolkit (Transformer-AE 神经网络异常检测 "
         "+ IsolationForest 浅层对照 + GBDT 健康评级 + 规则退化定位)",
         "", "## 一、总体健康状况", "",
         "| 健康等级 | 日志数 | 占比 |", "|---|---|---|",
         f"| 健康/良好 (≥55分) | {n_ok} | {n_ok/n*100:.0f}% |",
         f"| 退化 (25~55分) | {n_warn} | {n_warn/n*100:.0f}% |",
         f"| 严重退化 (<25分) | {n_bad} | {n_bad/n*100:.0f}% |", "",
         f"- 平均健康分 **{mean_score:.1f}** / 平均预测 ATE **{mean_ate:.3f} m**"]

    # 异常检测
    if len(anom):
        L += ["", "## 二、逐帧异常检测结果", "",
              f"- IsolationForest (浅层): 全部日志异常率均值 **{anom.mean()*100:.2f}%** / "
              f"最大 **{anom.max()*100:.2f}%** / 告警 (>{ANOMALY_RATE_ALARM*100:.0f}%) "
              f"**{n_alarm} 条**"]
        if len(nn):
            L += [f"- Transformer-AE (神经网络): 异常率均值 **{nn.mean()*100:.2f}%** / "
                  f"最大 **{nn.max()*100:.2f}%** / 告警 **{n_alarm_nn} 条**"]
        if "分级" in df:
            has_nn = "NN异常率" in df and df["NN异常率"].notna().any()
            head = "| 分级 | 日志数 | IForest异常率" + (" | Transformer-AE异常率 |" if has_nn else " |")
            L += ["", "  异常率 × 健康分级交叉验证 (异常模型与健康评级应一致, 两列都应单调):", "",
                  head, "|---|---|---|" + ("---|" if has_nn else "")]
            for g, sub in df.dropna(subset=["巡检异常率"]).groupby("分级"):
                row = f"| {g} | {len(sub)} | {sub['巡检异常率'].mean()*100:.2f}%"
                if has_nn:
                    nn_v = sub["NN异常率"].dropna()
                    row += f" | {nn_v.mean()*100:.2f}%" if len(nn_v) else " | —"
                L.append(row + " |")

    # 重点日志清单
    has_nn = "NN异常率" in df and df["NN异常率"].notna().any()
    L += ["", "## 三、重点日志清单 (按健康分升序, 最需关注的 10 条)", "",
          "| 日志 | 场景 | 健康分 | 分级 | 预测ATE | IForest率 | NN率 | 退化时段 | 建议 |",
          "|---|---|---|---|---|---|---|---|---|"]
    worst = df.dropna(subset=["健康分"]).nsmallest(10, "健康分")
    for _, r in worst.iterrows():
        adv = ADVICE.get(r["分级"], "—")
        nn_v = r.get("NN异常率", np.nan)
        nn_cell = f"{nn_v*100:.1f}%" if has_nn and np.isfinite(nn_v) else "—"
        L.append(f"| {r['文件']} | {r['场景']} | {r['健康分']:.0f} | {r['分级']} "
                 f"| {r['预测ATE']:.3f} m | {r.get('巡检异常率', float('nan'))*100:.1f}% "
                 f"| {nn_cell} "
                 f"| {r.get('退化时段数', 0)} | {adv} |")

    # 退化时段汇总
    if "退化时段数" in df:
        total_segs = int(df["退化时段数"].sum())
        n_degraded = int((df["退化时段数"] > 0).sum())
        L += ["", "## 四、退化时段汇总", "",
              f"- 检出退化时段共 **{total_segs} 段**, 涉及 **{n_degraded}** 条日志",
              f"- 主导原因分布见各日志明细 (①位置突变/抖动 ②姿态异常 ③一致性崩坏)"]

    # 分方法统计
    if "方法" in df and "健康分" in df:
        L += ["", "## 五、分方法统计", "",
              "| 方法 | 日志数 | 平均健康分 | 平均预测ATE | IForest率 | NN率 |",
              "|---|---|---|---|---|---|"]
        for g, sub in df.dropna(subset=["健康分"]).groupby("方法"):
            cells = [f"{sub['巡检异常率'].mean()*100:.2f}%"
                     if "巡检异常率" in sub else "—"]
            if has_nn:
                nn_v = sub["NN异常率"].dropna()
                cells.append(f"{nn_v.mean()*100:.2f}%" if len(nn_v) else "—")
            L.append(f"| {g} | {len(sub)} | {sub['健康分'].mean():.0f} "
                     f"| {sub['预测ATE'].mean():.3f} m | " + " | ".join(cells) + " |")

    L += ["", "---", "*本报告由 UAV-Insight-Toolkit 自动生成 (AI 辅助开发, "
         "指标见 README 防泄漏验证章节)。纯平移慢漂移等自洽型退化无法通过无真值指标检出, "
         "详见已知局限。*"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="生成 VIO 日志巡检报告 (Markdown)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    paths = scan_dataset(args.data)
    print(f"[巡检] 扫描 {len(paths)} 条日志...")
    df = build_rows(paths)
    md = render_report(df)
    out = args.out or os.path.join("results", f"巡检报告_{datetime.now():%Y%m%d_%H%M}.md")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[保存] 巡检报告 → {out} ({len(md)} 字符)")


if __name__ == "__main__":
    main()
