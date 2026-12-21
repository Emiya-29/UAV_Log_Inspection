# -*- coding: utf-8 -*-
"""
退化定位 (Degradation Localization)
===================================
在时间轴上回答"什么时候出了问题、什么类型的问题"。

评分体系 (混合):
    A. 相对异常信号 —— 对轨迹自身鲁棒基线做 z-score, 用于时段内排序:
         z_jerk —— 位置突变/高频抖动   (指标①)
         z_ang  —— 姿态单帧跳变        (指标②, 用"局部上下文偏离"区分真实机动)
         z_cons —— 运动学一致性崩坏    (指标③)
    B. 绝对物理事件 —— 不依赖文件自身分布, 保证硬失败在任何数据上都能触发:
         单帧位移 > 15 m/s   (重定位瞬移)
         中值滤波后加速度 > 2.5g (非物理速度突变)
         角速度 > 300°/s     (姿态跳变/四元数翻转)
         姿态字面冻结 (3s 内零变化) 而平台在移动

合成综合异常分 (加权 + 中值滤波) 后:
    - 超过阈值 (默认 z=15) 的连续区间合并为"退化时段";
    - 每个时段给出主导原因与严重度, 按峰值排序返回。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from .traj_io import Trajectory
from .features import (jerk_series, speed_series, angular_rate_series,
                       consistency_series, _robust_z)

# 相对信号权重: jerk 突变 / 角速度异常 / 一致性崩坏
W_JERK, W_ANG, W_CONS = 1.0, 0.8, 1.2
SMOOTH_SEC = 0.6        # 综合分中值滤波平滑窗口
SEG_Z_THR = 15.0        # 退化时段判定阈值 (综合分)
MIN_SEG_SEC = 1.0       # 最短时段时长
MERGE_GAP_SEC = 1.0     # 相邻时段合并间距
ABS_EVENT_SCORE = 30.0  # 绝对物理事件的得分 (直接超过阈值)

# 绝对物理阈值
JUMP_SPEED = 15.0       # 单帧等效速度 (m/s)
HARSH_ACCEL = 25.0      # 中值滤波后加速度 (m/s², ~2.5g)
ANG_SNAP = 5.2          # 角速度 (rad/s, ~300°/s)


@dataclass
class DegradedSegment:
    t_start: float          # 秒
    t_end: float
    peak_z: float           # 峰值综合异常分
    mean_z: float
    cause: str              # 主导原因
    cause_detail: str       # 人话描述
    scores: dict = field(default_factory=dict)  # 各信号平均 z


class DegradationLocalizer:

    def __init__(self, traj: Trajectory):
        self.traj = traj
        self.signals = {}
        self.composite = None
        self._compute()

    # ------------------------------------------------------------------
    def _compute(self):
        traj = self.traj
        rate = traj.rate
        jerk = jerk_series(traj)
        speed = speed_series(traj)
        ang = angular_rate_series(traj)
        cons = consistency_series(traj, speed)

        # --- A1. jerk 相对异常 (对数压缩 + 全局鲁棒 z) ---
        z_jerk = np.clip(np.abs(_robust_z(np.log10(jerk + 1e-9))), 0, 40)

        # --- A2. 角速度相对异常 ---
        # 单帧跳变显著偏离"局部上下文中位数", 真实机动 (平滑持续转) 不会。
        k_ctx = max(int(4.0 * rate) | 1, 3)
        local_med = _median_filter(ang, k_ctx)
        z_ang = np.clip(np.abs(_robust_z(ang - local_med)), 0, 15)

        # --- A3. 一致性崩坏 (低速屏蔽 + 边界预热) ---
        fwd = cons["forward"].copy()
        speed_floor = max(0.3, float(np.percentile(speed, 25)))
        valid = speed > speed_floor
        warm = int(1.0 * rate)
        if valid.sum() > warm:
            fv = fwd[valid]
            base = np.percentile(fv, 75)
            mad = np.median(np.abs(fv - np.median(fv))) * 1.4826 + 1e-6
        else:
            base, mad = np.median(fwd), 1e-6
        drop = np.clip(base - fwd, 0, None) / mad * 1.5
        z_cons = np.where(valid, np.clip(drop, 0, 40), 0.0)
        z_cons[:warm] = 0.0

        # --- B. 绝对物理事件 ---
        dt = 1.0 / rate
        jump = np.zeros(len(z_jerk), dtype=bool)
        step_speed = np.linalg.norm(np.diff(traj.pos, axis=0), axis=1) / dt
        jump[:-1] = step_speed > JUMP_SPEED
        v_med = _median_filter(speed, max(int(0.3 * rate) | 1, 3))
        harsh = np.zeros(len(z_jerk), dtype=bool)
        harsh[:-1] = np.abs(np.diff(v_med)) / dt > HARSH_ACCEL
        snap = ang > ANG_SNAP
        k3 = max(int(3.0 * rate) | 1, 3)
        exact_frozen = (_moving_max(ang, k3) - _moving_min(ang, k3)) < 1e-9
        abs_events = jump | harsh | snap | (exact_frozen & (speed > 0.3))

        self.signals = dict(jerk=z_jerk, ang=z_ang, cons=z_cons,
                            jerk_raw=jerk, ang_raw=ang, cons_raw=fwd, speed=speed,
                            abs_events=abs_events)

        composite = W_JERK * z_jerk + W_ANG * z_ang + W_CONS * z_cons
        composite = np.where(abs_events, np.maximum(composite, ABS_EVENT_SCORE), composite)
        k = max(int(SMOOTH_SEC * rate) | 1, 3)
        composite = _median_filter(composite, k)
        self.composite = composite

    # ------------------------------------------------------------------
    def segments(self) -> List[DegradedSegment]:
        traj = self.traj
        rate = traj.rate
        z = self.composite
        t = traj.t
        hot = z > SEG_Z_THR
        segs_idx = _bool_runs(hot)
        min_len = max(int(MIN_SEG_SEC * rate), 2)
        merge_gap = int(MERGE_GAP_SEC * rate)

        merged = []
        for s in segs_idx:
            if merged and s[0] - merged[-1][1] <= merge_gap:
                merged[-1] = (merged[-1][0], s[1])
            else:
                merged.append(list(s))

        out = []
        for i0, i1 in merged:
            if i1 - i0 < min_len:
                continue
            sl = slice(i0, i1)
            sc = {k: float(np.mean(self.signals[k][sl])) for k in ("jerk", "ang", "cons")}
            if self.signals["abs_events"][sl].any():
                sc["abs"] = ABS_EVENT_SCORE
            cause_map = {
                "jerk": ("位置突变/抖动", "位置轨迹出现非物理跳变或高频抖动 (跟踪丢失-重定位/尺度漂移)"),
                "ang": ("姿态异常", "角速度单帧跳变或移动中姿态冻结 (姿态估计跳变/失效)"),
                "cons": ("一致性崩坏", "速度方向与机体朝向解耦 (位置与姿态估计之一出错)"),
                "abs": ("非物理事件", "检测到超越物理包络的突变 (瞬移/姿态翻转/字面冻结)"),
            }
            key = max(sc, key=sc.get)
            out.append(DegradedSegment(
                t_start=float(t[i0]), t_end=float(t[min(i1, len(t)) - 1]),
                peak_z=float(np.max(z[sl])), mean_z=float(np.mean(z[sl])),
                cause=cause_map[key][0], cause_detail=cause_map[key][1],
                scores=sc,
            ))
        out.sort(key=lambda s: s.peak_z, reverse=True)
        return out

    # ------------------------------------------------------------------
    def degradation_fraction(self) -> float:
        """时间轴上处于退化状态的比例"""
        return float(np.mean(self.composite > SEG_Z_THR))

    # ------------------------------------------------------------------
    def phase_analysis(self, n_phases: int = 6) -> list:
        """
        渐进型退化的相位定位: 将轨迹等分为 n 段, 统计各段综合异常均值
        与主导信号, 标出相对最差的相位 (适合无局部尖峰的整体漂移)。
        """
        n = len(self.composite)
        edges = np.linspace(0, n, n_phases + 1).astype(int)
        phases = []
        for k in range(n_phases):
            if edges[k + 1] - edges[k] < 3:
                continue
            sl = slice(edges[k], edges[k + 1])
            sc = {key: float(np.mean(self.signals[key][sl]))
                  for key in ("jerk", "ang", "cons")}
            phases.append(dict(
                phase=k + 1,
                t0=float(self.traj.t[edges[k]]),
                t1=float(self.traj.t[edges[k + 1] - 1]),
                mean_composite=float(np.mean(self.composite[sl])),
                scores=sc,
                dominant=max(sc, key=sc.get),
            ))
        if len(phases) >= 3:
            vals = np.array([p["mean_composite"] for p in phases])
            med = np.median(vals)
            mad = np.median(np.abs(vals - med)) * 1.4826 + 1e-6
            for p in phases:
                p["worst"] = bool(p["mean_composite"] > med + mad)
        else:
            for p in phases:
                p["worst"] = False
        return phases


# ======================================================================
# 工具
# ======================================================================
def _median_filter(x: np.ndarray, k: int) -> np.ndarray:
    """一维滑动中值滤波 (same 长度)"""
    if k <= 1:
        return x
    n = len(x)
    half = k // 2
    pad = np.pad(x, half, mode="edge")
    if len(pad) < k:
        return x.copy()
    from numpy.lib.stride_tricks import sliding_window_view
    return np.median(sliding_window_view(pad, k), axis=1)[:n]


def _moving_min(x: np.ndarray, k: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    n = len(x)
    if k <= 1 or n < k:
        return x.copy()
    half = k // 2
    pad = np.pad(x, half, mode="edge")
    return sliding_window_view(pad, k).min(axis=1)[:n]


def _moving_median(x: np.ndarray, k: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    n = len(x)
    if k <= 1 or n < k:
        return x.copy()
    half = k // 2
    pad = np.pad(x, half, mode="edge")
    return np.median(sliding_window_view(pad, k), axis=1)[:n]


def _moving_max(x: np.ndarray, k: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    n = len(x)
    if k <= 1 or n < k:
        return x.copy()
    half = k // 2
    pad = np.pad(x, half, mode="edge")
    return sliding_window_view(pad, k).max(axis=1)[:n]


def _bool_runs(mask: np.ndarray):
    """True 连续区间 → [(i0,i1), ...] 半开区间"""
    if not mask.any():
        return []
    d = np.diff(mask.astype(int))
    starts = list(np.where(d == 1)[0] + 1)
    ends = list(np.where(d == -1)[0] + 1)
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(len(mask))
    return [(s, e) for s, e in zip(starts, ends) if e > s]
