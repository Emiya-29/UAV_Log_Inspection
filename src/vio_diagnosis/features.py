# -*- coding: utf-8 -*-
"""
无真值 VIO 健康特征提取
=======================
仅依赖 timestamp + xyz + 四元数, 实现五类健康指标:

① 轨迹平滑度 / 加加速度 (Jerk) 异常
    - 对位置做三阶差分得到 jerk, 统计鲁棒分位数 / 尖峰率 / 高频能量占比;
    - VIO 跟踪丢失-重定位、尺度漂移表现为非物理突变或高频抖动。

② 四元数测地线角速度连续性
    - 相邻帧相对旋转角 2*arccos(|<q1,q2>|) / dt 得角速度;
    - 健康角速度应平滑; 尖峰 = 姿态跳变, 长时间近零 = 姿态冻结。

③ 运动学一致性 (速度方向 vs 机体朝向)
    - 速度方向与机体轴的加权余弦对齐度 (滑窗统计);
    - 偏航角变化与水平航向变化的相关性 (自洽性, 无需真值)。

④ 四元数符号连续性与归一化 (在 traj_io 加载时统计)

⑤ 静止/匀速段自检 (自监督锚点)
    - 自动检测低速段, 检查段内姿态漂移率与位置漂移速度。

输出:
    - extract_features(traj) -> dict  每文件特征向量 (喂给小模型)
    - compute_window_series(traj) -> dict  滑窗时间序列 (用于退化定位可视化)
"""

from __future__ import annotations

import numpy as np

from .traj_io import Trajectory, quat_rotate, quat_to_rpy, quat_geodesic_angle

# 滑窗长度 (秒) —— 用于一致性等需要统计量的序列
WIN_SEC = 2.0
# 静止段判定的最大速度 (m/s)
STATIC_SPEED_THR = 0.08
# 静止段最短持续时间 (秒)
STATIC_MIN_DUR = 2.0


# ======================================================================
# 内部工具
# ======================================================================
def _central_diff(x: np.ndarray, dt: float) -> np.ndarray:
    """中心差分 (边缘用单侧), 输入 (n,) 或 (n,d)"""
    d = np.gradient(x, dt, axis=0)
    return d


def _robust_z(x: np.ndarray) -> np.ndarray:
    """基于中位数/MAD 的鲁棒 z-score"""
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad < 1e-9:
        std = np.std(x)
        if std < 1e-9:
            return np.zeros_like(x)
        return (x - med) / std
    return (x - med) / mad


def _moving_fn(x: np.ndarray, win: int, fn) -> np.ndarray:
    """滑动窗口统计 (same 长度, 边缘截断)"""
    n = len(x)
    win = max(int(win), 1)
    out = np.empty(n)
    half = win // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = fn(x[lo:hi])
    return out


# ======================================================================
# ① 轨迹平滑度 / Jerk
# ======================================================================
def jerk_series(traj: Trajectory) -> np.ndarray:
    """|jerk| 序列 (m/s^3), 中心差分三阶"""
    dt = 1.0 / traj.rate
    v = _central_diff(traj.pos, dt)
    a = _central_diff(v, dt)
    j = _central_diff(a, dt)
    return np.linalg.norm(j, axis=1)


def jerk_features(jerk: np.ndarray, speed: np.ndarray, rate: float) -> dict:
    return {
        "jerk_p50": float(np.median(jerk)),
        "jerk_p95": float(np.percentile(jerk, 95)),
        "jerk_p999": float(np.percentile(jerk, 99.9)),
        # 尖峰率: 超出鲁棒基线 (中位数 + 8*MAD) 的样本比例
        "jerk_spike_rate": float(np.mean(_robust_z(jerk) > 8.0)),
        # 速度归一化 jerk (跨速度水平可比): jerk / (v_median * rate^2)
        "jerk_p95_norm": float(np.percentile(jerk, 95)
                               / max(np.median(speed) * rate ** 2, 1e-6)),
    }


# ======================================================================
# ② 角速度连续性
# ======================================================================
def angular_rate_series(traj: Trajectory) -> np.ndarray:
    """测地线角速度序列 (rad/s)"""
    dt = 1.0 / traj.rate
    ang = quat_geodesic_angle(traj.quat[:-1], traj.quat[1:]) / dt
    return np.concatenate([ang[:1], ang])  # 长度对齐 n


def angular_features(ang_rate: np.ndarray, speed: np.ndarray, rate: float) -> dict:
    z = _robust_z(ang_rate)
    # 姿态冻结: 连续 2s 角速度 < 0.5°/s 而平台在移动 (≥0.3 m/s)。
    # 健康平台有大量正常直线平飞 (冻结占比高), 退化运行中反而稀少 —— 强负相关信号。
    from .localize import _moving_median
    k = max(int(2.0 * rate) | 1, 3)
    ang_med = _moving_median(ang_rate, k)
    spd_med = _moving_median(speed, k)
    frozen = (ang_med < np.deg2rad(0.5)) & (spd_med > 0.3)
    return {
        "ang_rate_p50": float(np.median(ang_rate)),
        "ang_rate_p95": float(np.percentile(ang_rate, 95)),
        "ang_rate_max": float(np.max(ang_rate)),
        "ang_spike_rate": float(np.mean(z > 8.0)),
        "ang_freeze_fraction": float(np.mean(frozen)),
    }


# ======================================================================
# ③ 运动学一致性
# ======================================================================
def consistency_series(traj: Trajectory, speed: np.ndarray) -> dict:
    """
    滑窗一致性序列:
      cons_x / cons_y / cons_z : 速度方向与机体各轴的对齐度 (加权 |cos|)
      yaw_heading_corr        : 偏航角变化 vs 水平航向变化的滑窗相关系数
    """
    dt = 1.0 / traj.rate
    win = max(int(WIN_SEC * traj.rate), 3)

    v = _central_diff(traj.pos, dt)
    vhat = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    # 机体轴在世界系中的方向
    axes = {}
    for k, name in enumerate("xyz"):
        body = np.zeros_like(v)
        body[:, k] = 1.0
        axes[name] = quat_rotate(traj.quat, body)

    w = speed / (np.median(speed) + 1e-9)  # 速度加权: 低速时方向不可信
    w = np.clip(w, 0, 3)
    cons = {}
    for name, ax in axes.items():
        c = np.abs(np.sum(ax * vhat, axis=1))  # |cos|, 允许机体轴反装
        cons[name] = _weighted_moving_mean(c, w, win)

    # 前向对齐度 = max(|cos_x|, |cos_y|) 的滑窗均值 (无人机前向定义不固定)
    fwd = np.maximum(np.abs(np.sum(axes["x"] * vhat, axis=1)),
                     np.abs(np.sum(axes["y"] * vhat, axis=1)))
    cons["forward"] = _weighted_moving_mean(fwd, w, win)

    # 偏航 vs 航向相关性
    yaw = quat_to_rpy(traj.quat)[:, 2]
    yaw_unwrap = np.unwrap(yaw)
    with np.errstate(invalid="ignore", divide="ignore"):
        heading = np.arctan2(v[:, 1], v[:, 0])
    heading_unwrap = np.unwrap(np.nan_to_num(heading, nan=0.0))
    # 1s 尺度的变化量 (去掉慢漂移)
    lag = max(int(1.0 * traj.rate), 2)
    dyaw = yaw_unwrap[lag:] - yaw_unwrap[:-lag]
    dhead = heading_unwrap[lag:] - heading_unwrap[:-lag]
    corr_win = max(int(5.0 * traj.rate), 10)
    corr = _rolling_corr(dyaw, dhead, corr_win)
    cons["yaw_heading_corr"] = corr

    return cons


def _weighted_moving_mean(x: np.ndarray, w: np.ndarray, win: int) -> np.ndarray:
    """滑窗加权均值 (权重由速度决定, 低速样本方向不可信)"""
    n = len(x)
    win = min(max(win, 1), n)
    half = win // 2
    csx = np.concatenate([[0], np.cumsum(x * w)])
    csw = np.concatenate([[0], np.cumsum(w)])
    idx = np.arange(n)
    lo = np.maximum(0, idx - half)
    hi = np.minimum(n, idx + half + 1)
    return (csx[hi] - csx[lo]) / np.maximum(csw[hi] - csw[lo], 1e-9)


def _rolling_corr(a: np.ndarray, b: np.ndarray, win: int) -> np.ndarray:
    """滑窗 Pearson 相关系数, 输入等长; 输出前 lag 个点用首值回填对齐"""
    n = len(a)
    out = np.zeros(n)
    half = win // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        x, y = a[lo:hi], b[lo:hi]
        if len(x) < 5:
            out[i] = 0.0
            continue
        xs, ys = x - x.mean(), y - y.mean()
        denom = np.sqrt(np.sum(xs ** 2) * np.sum(ys ** 2))
        out[i] = float(np.sum(xs * ys) / denom) if denom > 1e-9 else 0.0
    return out


def consistency_features(cons: dict) -> dict:
    fwd = cons["forward"]
    corr = cons["yaw_heading_corr"]
    return {
        # 前向对齐度低分位: 长期不一致
        "cons_forward_p20": float(np.percentile(fwd, 20)),
        "cons_forward_p50": float(np.median(fwd)),
        # 偏航-航向相关性低分位
        "yaw_head_corr_p25": float(np.percentile(corr, 25)),
        "yaw_head_corr_p50": float(np.median(corr)),
        # 对齐度崩溃比例 (低于 0.15 视为崩坏)
        "cons_breakdown_rate": float(np.mean(fwd < 0.15)),
    }


# ======================================================================
# ⑤ 静止段自检 (自监督锚点)
# ======================================================================
def detect_static_segments(traj: Trajectory, speed: np.ndarray):
    """检测静止段 (速度连续 WIN_SEC 低于阈值), 返回 [(i0,i1), ...] 索引区间"""
    win = max(int(WIN_SEC * traj.rate), 3)
    slow = _moving_fn(speed, win, np.max) < STATIC_SPEED_THR
    segs = []
    i = 0
    n = len(slow)
    min_len = int(STATIC_MIN_DUR * traj.rate)
    while i < n:
        if slow[i]:
            j = i
            while j < n and slow[j]:
                j += 1
            if j - i >= min_len:
                segs.append((i, j))
            i = j
        else:
            i += 1
    return segs


def static_selfcheck_features(traj: Trajectory, speed: np.ndarray, ang_rate: np.ndarray) -> dict:
    """静止段内: 姿态应不变、位置速度应≈0。漂移即退化信号。"""
    segs = detect_static_segments(traj, speed)
    coverage = sum(j - i for i, j in segs) / max(len(speed), 1)
    pos_drift_rates, att_drift_rates = [], []
    dt = 1.0 / traj.rate
    for i0, i1 in segs:
        if i1 - i0 < 3:
            continue
        seg_pos = traj.pos[i0:i1]
        seg_ang = ang_rate[i0:i1]
        dur = (i1 - i0) * dt
        # 位置漂移速度: 段内位移 / 时长 (净漂移), 以及最大瞬时速度
        net = np.linalg.norm(seg_pos[-1] - seg_pos[0]) / max(dur, 1e-6)
        pos_drift_rates.append(net)
        # 姿态漂移率: 段内总旋转角 / 时长
        total_rot = quat_geodesic_angle(
            traj.quat[i0][None, :], traj.quat[i1 - 1][None, :])[0]
        att_drift_rates.append(total_rot / max(dur, 1e-6))
    return {
        # 静止段覆盖率: 覆盖率太低说明轨迹全程机动, 该指标证据不足
        "static_coverage": float(coverage),
        # 静止段位置净漂移速度 (m/s), 健康应 < 0.02
        "static_pos_drift_max": float(max(pos_drift_rates)) if pos_drift_rates else 0.0,
        # 静止段姿态漂移率 (rad/s), 健康应 < 0.01
        "static_att_drift_max": float(max(att_drift_rates)) if att_drift_rates else 0.0,
    }


# ======================================================================
# 汇总
# ======================================================================
def speed_series(traj: Trajectory) -> np.ndarray:
    dt = 1.0 / traj.rate
    return np.linalg.norm(_central_diff(traj.pos, dt), axis=1)


def motion_features(traj: Trajectory, speed: np.ndarray) -> dict:
    """运动上下文特征 (供模型校准, 非健康指标)"""
    pos = traj.pos
    return {
        "speed_p50": float(np.median(speed)),
        "speed_p95": float(np.percentile(speed, 95)),
        "speed_max": float(np.max(speed)),
        "path_length": traj.path_length,
        "duration": traj.duration,
        "height_range": float(np.ptp(pos[:, 2])),
        "xy_range": float(max(np.ptp(pos[:, 0]), np.ptp(pos[:, 1]))),
    }


def extract_features(traj: Trajectory) -> dict:
    """
    提取单条轨迹的全部健康特征 (仅无真值指标)。
    返回扁平 dict, 可直接构造特征矩阵。
    """
    jerk = jerk_series(traj)
    speed = speed_series(traj)
    ang = angular_rate_series(traj)
    cons = consistency_series(traj, speed)

    feats = {}
    feats.update(jerk_features(jerk, speed, traj.rate))
    feats.update(angular_features(ang, speed, traj.rate))
    feats.update(consistency_features(cons))
    feats.update(static_selfcheck_features(traj, speed, ang))
    feats.update(motion_features(traj, speed))
    # 指标④: 四元数数据质量 (加载时已统计)
    feats["quat_sign_flip_rate"] = traj.sign_flip_fraction
    feats["quat_norm_err_max"] = traj.norm_err_max
    feats["quat_norm_err_mean"] = traj.norm_err_mean
    feats["dt_jitter"] = traj.dt_jitter
    return feats


FEATURE_DESC = {
    # ① Jerk / 平滑度
    "jerk_p50": "① 加加速度中位数 (m/s³)",
    "jerk_p95": "① 加加速度 P95 (m/s³)",
    "jerk_p999": "① 加加速度 P99.9 (m/s³)",
    "jerk_spike_rate": "① Jerk 尖峰率 (鲁棒z>8)",
    "jerk_p95_norm": "① 速度归一化 Jerk P95",
    # ② 角速度连续性
    "ang_rate_p50": "② 角速度中位数 (rad/s)",
    "ang_rate_p95": "② 角速度 P95 (rad/s)",
    "ang_rate_max": "② 角速度最大值 (rad/s)",
    "ang_spike_rate": "② 角速度尖峰率",
    "ang_freeze_fraction": "② 姿态冻结占比 (移动中角速度≈0)",
    # ③ 运动学一致性
    "cons_forward_p20": "③ 前向对齐度 P20",
    "cons_forward_p50": "③ 前向对齐度中位数",
    "yaw_head_corr_p25": "③ 偏航-航向相关性 P25",
    "yaw_head_corr_p50": "③ 偏航-航向相关性中位数",
    "cons_breakdown_rate": "③ 一致性崩坏率 (对齐度<0.15)",
    # ④ 四元数质量
    "quat_sign_flip_rate": "④ 四元数符号翻转率",
    "quat_norm_err_max": "④ 四元数模长偏差最大值",
    "quat_norm_err_mean": "④ 四元数模长偏差均值",
    # ⑤ 静止段自检
    "static_coverage": "⑤ 静止段覆盖率",
    "static_pos_drift_max": "⑤ 静止段位置漂移速度最大值 (m/s)",
    "static_att_drift_max": "⑤ 静止段姿态漂移率最大值 (rad/s)",
    # 上下文
    "speed_p50": "速度中位数 (m/s)",
    "speed_p95": "速度 P95 (m/s)",
    "speed_max": "速度最大值 (m/s)",
    "path_length": "轨迹总长 (m)",
    "duration": "时长 (s)",
    "height_range": "高度变化范围 (m)",
    "xy_range": "水平范围 (m)",
    "dt_jitter": "时间戳抖动 (s)",
}


# ======================================================================
# 逐帧日志信号 (供异常检测模型 / 序列模型使用, 与手工特征同原料)
# ======================================================================
def align_len(v: np.ndarray, n: int) -> np.ndarray:
    """把序列对齐到长度 n (头部回填首值 / 截断)"""
    v = np.asarray(v, dtype=float)
    if len(v) >= n:
        return v[:n]
    pad = np.full(n - len(v), v[0] if len(v) else 0.0)
    return np.concatenate([pad, v])


def frame_signals(traj: Trajectory) -> np.ndarray:
    """(n, 8) 逐帧信号, 全部无真值:
    速度 / |加速度| / |加加速度| / 角速度 / 前向对齐度 / 垂直对齐度 /
    偏航-航向相关 / 四元数模长误差
    """
    dt = 1.0 / traj.rate
    v = _central_diff(traj.pos, dt)
    speed = np.linalg.norm(v, axis=1)
    accel = np.linalg.norm(_central_diff(v, dt), axis=1)
    jerk = jerk_series(traj)
    ang = angular_rate_series(traj)
    cons = consistency_series(traj, speed)
    quat_err = np.abs(np.linalg.norm(traj.quat, axis=1) - 1.0)

    n = len(traj.t)
    sig = np.column_stack([
        align_len(speed, n), align_len(accel, n), align_len(jerk, n),
        align_len(ang, n), align_len(cons["forward"], n),
        align_len(cons["z"], n), align_len(cons["yaw_heading_corr"], n),
        align_len(quat_err, n),
    ])
    return np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
