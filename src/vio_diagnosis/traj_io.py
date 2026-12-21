# -*- coding: utf-8 -*-
"""
VIO 轨迹文件 IO 模块
=====================
支持读取 VIO 系统输出的位姿轨迹文件（TUM 格式）::

    timestamp  tx  ty  tz  qx  qy  qz  qw      (以空白符分隔, .txt)
    timestamp  tx  ty  tz  qw  qx  qy  qz      (部分系统标量在前, .csv)

主要能力:
    1. 自动识别分隔符 (空格 / 逗号) 与四元数约定 (qw-first vs qw-last);
    2. 符号连续性修复 (q 与 -q 双覆盖问题, 修复前先统计翻转次数);
    3. 统一重采样到固定频率 (默认 10 Hz), 位置线性插值 + 四元数 SLERP,
       消除不同 VIO 输出频率差异 (0.05s vs 0.1s) 对特征的影响。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# 统一输出约定: 内部一律使用 (qw, qx, qy, qz) 标量在前
QUAT_W_FIRST = "wxyz"
QUAT_W_LAST = "xyzw"


@dataclass
class Trajectory:
    """归一化后的轨迹数据 (重采样后, 四元数 w-first 且符号连续、已归一化)"""

    t: np.ndarray                 # (n,) 相对时间, 从 0 开始, 单位 s
    pos: np.ndarray               # (n,3) 位置
    quat: np.ndarray              # (n,4) 四元数 (w,x,y,z)
    rate: float                    # 重采样频率 Hz
    # ---------- 原始数据质量信息 (在重采样前统计) ----------
    raw_n: int = 0                 # 原始样本数
    raw_rate: float = 0.0          # 原始中位频率 Hz
    dt_jitter: float = 0.0         # 原始时间戳抖动 (dt 的 MAD)
    sign_flip_fraction: float = 0.0  # 相邻四元数点积<0 的比例 (双覆盖翻转)
    norm_err_mean: float = 0.0     # 四元数模长偏差均值
    norm_err_max: float = 0.0      # 四元数模长偏差最大值
    quat_order_detected: str = QUAT_W_LAST  # 检测到的原始约定
    source_path: str = ""
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    @property
    def path_length(self) -> float:
        if len(self.pos) < 2:
            return 0.0
        return float(np.sum(np.linalg.norm(np.diff(self.pos, axis=0), axis=1)))

    def rpy(self) -> np.ndarray:
        """欧拉角 (roll, pitch, yaw), 单位 rad"""
        return quat_to_rpy(self.quat)


# ======================================================================
# 基础四元数工具
# ======================================================================
def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """四元数乘法, 输入输出均为 (...,4) (w,x,y,z)"""
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] *= -1
    return out


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, 1e-12)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """用四元数 (w,x,y,z) 旋转向量 v (...,3)"""
    qv = np.concatenate([np.zeros(v.shape[:-1] + (1,)), v], axis=-1)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[..., 1:]


def quat_geodesic_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """两四元数间的测地线旋转角 (rad): 2*arccos(|<q1,q2>|), 对符号不敏感"""
    dot = np.abs(np.sum(q1 * q2, axis=-1))
    return 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))


def quat_to_rpy(q: np.ndarray) -> np.ndarray:
    """四元数 (w,x,y,z) → 欧拉角 (roll, pitch, yaw) rad"""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], axis=-1)


def _slerp(q0: np.ndarray, q1: np.ndarray, u: np.ndarray) -> np.ndarray:
    """批量球面插值: q0,q1 (4,), u (m,) → (m,4)。u 可越界(线性外推角速度)"""
    q0 = q0 / max(np.linalg.norm(q0), 1e-12)
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    if np.dot(q0, q1) < 0:  # 保持同半球
        q1 = -q1
    dot = np.clip(np.dot(q0, q1), -1.0, 1.0)
    theta = np.arccos(dot)
    if theta < 1e-6:  # 角度太小, 线性插值足够
        out = q0[None, :] + u[:, None] * (q1 - q0)[None, :]
        return quat_normalize(out)
    s = np.sin(theta)  # 标量
    out = (np.sin((1 - u)[:, None] * theta) * q0[None, :]
           + np.sin(u[:, None] * theta) * q1[None, :]) / s
    return quat_normalize(out)


# ======================================================================
# 读取与预处理
# ======================================================================
def load_raw(path: str) -> np.ndarray:
    """读取 8 列位姿文件, 自动识别空格/逗号分隔。返回 (n,8) float 数组。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"文件不存在: {path}")
    try:
        data = np.loadtxt(path, delimiter=None)  # 自动按空白符切分
    except ValueError:
        data = np.loadtxt(path, delimiter=",")
    data = np.atleast_2d(np.asarray(data, dtype=float))
    if data.shape[1] < 8:
        raise ValueError(
            f"文件至少需要 8 列 (timestamp xyz qxyzw), 实际只有 {data.shape[1]} 列: {path}")
    return data[:, :8]


def detect_quat_order(quat_raw: np.ndarray, pos: np.ndarray, t: np.ndarray) -> str:
    """
    自动检测四元数约定 (标量在前 wxyz / 在后 xyzw)。

    判据 —— 运动学一致性 (指标③的核心思想):
    用两种约定分别计算机体前向轴与速度方向的对齐度, 取对齐更强(更稳定)的约定。
    退化数据本身可能一致性差, 因此对两种约定只做相对比较。
    """
    if quat_raw.shape[0] < 10:
        return QUAT_W_LAST

    scores = {}
    for order in (QUAT_W_FIRST, QUAT_W_LAST):
        q = quat_raw if order == QUAT_W_FIRST else quat_raw[:, [3, 0, 1, 2]]
        q = quat_normalize(_ensure_sign_continuity(q))
        # 速度方向 (中心差分)
        dt = np.diff(t)
        dt[dt <= 0] = 1e-3
        v = np.diff(pos, axis=0) / dt[:, None]
        speed = np.linalg.norm(v, axis=1)
        thr = np.percentile(speed, 60)
        if thr < 1e-6:
            scores[order] = -1.0
            continue
        mask = speed > thr
        vhat = v[mask] / speed[mask][:, None]
        # 机体三根轴与世界系速度的对齐度, 取最强的那一根 (无人机机体轴定义不统一)
        align = []
        for axis in range(3):
            body_axis = quat_rotate(q[:-1][mask], np.tile(np.eye(3)[axis], (mask.sum(), 1)))
            c = np.abs(np.sum(body_axis * vhat, axis=1))
            align.append(np.median(c))
        scores[order] = max(align)
    return QUAT_W_FIRST if scores[QUAT_W_FIRST] > scores[QUAT_W_LAST] else QUAT_W_LAST


def _ensure_sign_continuity(q: np.ndarray) -> np.ndarray:
    """翻转 q 符号使得相邻点积 >= 0 (处理双覆盖)"""
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def load_trajectory(path: str,
                    quat_order: str = "auto",
                    target_rate: float = 10.0) -> Trajectory:
    """
    读取轨迹文件并归一化。

    :param path: 文件路径 (.txt / .csv, 8 列)
    :param quat_order: 'auto' 自动检测 / 'wxyz' / 'xyzw'
    :param target_rate: 重采样频率 Hz (不超过原始频率)
    :return: Trajectory 对象
    """
    raw = load_raw(path)
    t = raw[:, 0]
    pos = raw[:, 1:4]
    quat_raw = raw[:, 4:8]

    # ---- 时间戳检查 ----
    order_mask = np.argsort(t, kind="stable")
    raw = raw[order_mask]
    t, pos, quat_raw = t[order_mask], pos[order_mask], quat_raw[order_mask]
    t = t - t[0]
    dt = np.diff(t)
    valid = dt > 1e-6
    raw_dt_jitter = float(np.median(np.abs(dt[valid] - np.median(dt[valid])))) if valid.sum() > 5 else 0.0
    raw_rate = 1.0 / float(np.median(dt[valid])) if valid.sum() > 5 else target_rate

    # ---- 原始四元数质量指标 (指标④, 在任何修复之前统计) ----
    nrm = np.linalg.norm(quat_raw, axis=1)
    norm_err_mean = float(np.mean(np.abs(nrm - 1.0)))
    norm_err_max = float(np.max(np.abs(nrm - 1.0)))
    dots = np.sum(quat_raw[:-1] * quat_raw[1:], axis=1)
    sign_flip_fraction = float(np.mean(dots < 0)) if len(dots) else 0.0

    # ---- 约定检测与转换到 w-first ----
    if quat_order == "auto":
        quat_order = detect_quat_order(quat_raw, pos, t)
    q = quat_raw if quat_order == QUAT_W_FIRST else quat_raw[:, [3, 0, 1, 2]]
    q = _ensure_sign_continuity(quat_normalize(q))

    # ---- 重采样到统一频率 ----
    rate = min(target_rate, raw_rate)
    n_out = max(int(t[-1] * rate) + 1, 2)
    t_new = np.arange(n_out) / rate
    pos_new = np.stack([np.interp(t_new, t, pos[:, k]) for k in range(3)], axis=1)
    quat_new = np.empty((n_out, 4))
    quat_new[0] = q[0]
    # SLERP 分段插值
    idx_hi = np.searchsorted(t, t_new, side="right") - 1
    idx_hi = np.clip(idx_hi, 0, len(t) - 2)
    seg_t0 = t[idx_hi]
    seg_dt = t[idx_hi + 1] - t[idx_hi]
    seg_dt[seg_dt <= 0] = 1e-6
    u = (t_new - seg_t0) / seg_dt
    for i in range(len(t_new)):
        quat_new[i] = _slerp(q[idx_hi[i]], q[idx_hi[i] + 1], np.array([u[i]]))[0]

    return Trajectory(
        t=t_new, pos=pos_new, quat=quat_new, rate=rate,
        raw_n=len(raw), raw_rate=raw_rate, dt_jitter=raw_dt_jitter,
        sign_flip_fraction=sign_flip_fraction,
        norm_err_mean=norm_err_mean, norm_err_max=norm_err_max,
        quat_order_detected=quat_order,
        source_path=path,
    )


# ======================================================================
# 数据集扫描 (data/{method}/{scene}/{ATE}.txt|csv)
# ======================================================================
_ATE_RE = re.compile(r"^(\d+(?:\.\d+)?)\.(txt|csv)$", re.IGNORECASE)


def parse_dataset_path(path: str) -> dict:
    """
    解析 data 目录约定: data/<method>/<scene>/<ate>.txt
    scene 命名: {场景}_{day|night}_{high|mid|low|none}
    返回 dict(method, scene, texture, lighting, ate)
    """
    parts = os.path.normpath(path).split(os.sep)
    fname = parts[-1]
    method = parts[-3] if len(parts) >= 3 else "unknown"
    scene = parts[-2] if len(parts) >= 2 else "unknown"
    m = _ATE_RE.match(fname)
    ate = float(m.group(1)) if m else None

    texture, lighting = "unknown", "unknown"
    for lvl in ("none", "low", "mid", "high"):
        if f"_{lvl}" in scene:
            texture = lvl
            break
    for lig in ("day", "night"):
        if f"_{lig}" in scene:
            lighting = lig
            break
    return dict(method=method, scene=scene, texture=texture,
                lighting=lighting, ate=ate, is_error_file=fname.lower().startswith("error"))


def scan_dataset(data_dir: str) -> list:
    """扫描数据目录, 返回所有轨迹文件路径列表 (含 error 文件, 供推理)。"""
    out = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith((".txt", ".csv")):
                out.append(os.path.join(root, f))
    return sorted(out)
