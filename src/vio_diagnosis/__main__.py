# -*- coding: utf-8 -*-
"""
单文件预测 CLI
==============
用法 (在仓库根目录)::

    python -m vio_diagnosis data/ours/city_night_high/0.729782.txt
    python src/vio_diagnosis/__main__.py <轨迹文件> [--json]

输出: 健康分 / 分级 / 预测 ATE / 关键归因 / 退化时段表。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vio_diagnosis.traj_io import load_trajectory, parse_dataset_path
from vio_diagnosis.features import extract_features
from vio_diagnosis.health_model import HealthModel
from vio_diagnosis.localize import DegradationLocalizer


def diagnose_file(path: str, model: HealthModel) -> dict:
    traj = load_trajectory(path)
    feats = extract_features(traj)
    report = model.diagnose(feats)
    loc = DegradationLocalizer(traj)
    segs = loc.segments()
    phases = loc.phase_analysis()

    meta = parse_dataset_path(path)
    # 渐进型退化: 健康分低且硬时段稀少时, 用相位分析定位最差阶段
    phase_report = None
    if report.score < 60 and len(segs) <= 2 and phases:
        worst = [p for p in phases if p["worst"]]
        if worst:
            names = {"jerk": "位置突变/抖动", "ang": "姿态异常", "cons": "一致性崩坏"}
            phase_report = dict(
                desc="未发现突变型退化时段, 但存在渐进式退化相位:",
                phases=[dict(t0=round(p["t0"], 1), t1=round(p["t1"], 1),
                              level=round(p["mean_composite"], 1),
                              dominant=names[p["dominant"]]) for p in worst],
            )
        else:
            phase_report = dict(
                desc="退化水平全程均匀, 无时段聚集 (整体性退化, 如持续尺度/偏航漂移):",
                phases=[],
            )

    result = dict(
        file=path,
        duration=round(traj.duration, 1),
        path_length=round(traj.path_length, 1),
        samples=traj.raw_n,
        quat_order=traj.quat_order_detected,
        health_score=round(report.score, 1),
        health_range=[round(report.score_lo, 1), round(report.score_hi, 1)],
        grade=report.grade,
        ate_pred_m=round(report.ate_pred, 3),
        ate_pred_range_m=[round(report.ate_pred_lo, 3), round(report.ate_pred_hi, 3)],
        ate_true_m=meta["ate"],
        scene=meta["scene"], method=meta["method"],
        is_error_file=meta["is_error_file"],
        degraded_fraction=round(loc.degradation_fraction(), 3),
        top_factors=[(n, round(v, 3)) for n, v in report.top_factors],
        notes=report.notes,
        segments=[dict(t0=round(s.t_start, 2), t1=round(s.t_end, 2),
                       peak_z=round(s.peak_z, 1), cause=s.cause,
                       detail=s.cause_detail) for s in segs[:8]],
        phase_report=phase_report,
    )
    return result


def main():
    ap = argparse.ArgumentParser(description="VIO 轨迹健康诊断 (无需真值)")
    ap.add_argument("path", help="轨迹文件 (8列: timestamp xyz qx qy qz qw)")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = ap.parse_args()

    model = HealthModel.load()
    r = diagnose_file(args.path, model)

    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return

    bar_len = int(r["health_score"] / 100 * 30)
    print("=" * 62)
    print(f"  VIO 定位健康诊断  {os.path.basename(args.path)}")
    print("=" * 62)
    print(f"  健康分   : {'█' * bar_len}{'·' * (30 - bar_len)} "
          f"{r['health_score']:.0f}/100  (区间 {r['health_range'][0]:.0f}~{r['health_range'][1]:.0f})")
    print(f"  分级     : {r['grade']}")
    print(f"  预测 ATE : {r['ate_pred_m']:.3f} m  (区间 {r['ate_pred_range_m'][0]:.3f}~{r['ate_pred_range_m'][1]:.3f})"
          + (f"   [真值 {r['ate_true_m']:.3f} m]" if r["ate_true_m"] else ""))
    print(f"  轨迹     : {r['duration']} s / {r['path_length']} m / {r['samples']} 帧 / 四元数约定 {r['quat_order']}")
    print(f"  退化占比 : {r['degraded_fraction']*100:.1f}%")
    print("\n  ▎主要退化因子 (负值=拉低健康分):")
    for n, v in r["top_factors"]:
        print(f"    {n:44s} {v:+.3f}")
    print("\n  ▎规则提示:")
    for n in r["notes"]:
        print(f"    · {n}")
    if r["segments"]:
        print("\n  ▎退化时段定位 (突变型):")
        print(f"    {'时间区间':>14s}  {'峰值z':>6s}  主导原因")
        for s in r["segments"]:
            print(f"    {s['t0']:>6.1f}s ~ {s['t1']:<5.1f}s  {s['peak_z']:>6.1f}  {s['cause']} — {s['detail']}")
    else:
        print("\n  ▎退化时段定位: 未检测到突变型退化时段")

    ph = r.get("phase_report")
    if ph:
        print(f"\n  ▎{ph['desc']}")
        for p in ph["phases"]:
            print(f"    {p['t0']:6.1f}s ~ {p['t1']:<5.1f}s  异常水平 {p['level']:.1f}  主导: {p['dominant']}")

    if r.get("is_error_file"):
        print("\n  ⚠ 该文件被评估流程标记为 error (失败运行)。"
              "若轨迹统计特征仍自洽, 说明属于慢漂移型发散 —— "
              "纯平移漂移不破坏内部一致性, 是无真值指标的原理性盲区, 建议结合外部锚点复核。")
    print("=" * 62)


if __name__ == "__main__":
    main()
