# -*- coding: utf-8 -*-
"""
逐帧日志异常检测模型 (Isolation Forest)
======================================
"日志巡检"视角: 把 VIO 轨迹视为定位系统的**运行日志** (逐帧时间戳+状态记录)。

思路 (无监督异常检测, 与系统日志巡检同范式):
    1. 只用 **健康日志** (文件名 ATE ≤ HEALTHY_ATE) 的逐帧信号训练孤立森林,
       学习"正常运行"的帧级分布 —— 正常帧容易被隔离 (浅层即可切离),
       异常帧 (突变/失准/漂移) 需要更深的切分才能隔离;
    2. 推理时对每一帧打异常分 (越高越异常), 超过训练分位数阈值的帧标记为异常;
    3. 聚合成巡检指标: 逐帧异常率 / 异常时段 (连续异常段) / 峰值异常分。

标签 (文件名 ATE) 仅用于挑选训练日志与评估, 推理完全不需要真值。
"""

from __future__ import annotations

import os
import pickle

import numpy as np

from .features import frame_signals, _robust_z

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_iforest.pkl")

# 健康日志阈值: 只用优于该 ATE 的日志训练"正常画像"
HEALTHY_ATE = 0.12
# 训练分位阈值: 训练分数的 98% 分位为异常边界 (≈2% 误报预算)
CONTAMINATION = 0.02
# 训练用最大帧数 (随机下采样)
MAX_TRAIN_FRAMES = 150_000
# 异常时段: 最短持续 1.0s, 间隔 <0.5s 合并
MIN_SEG_SEC, MERGE_GAP_SEC = 1.0, 0.5


class FrameAnomalyModel:
    """孤立森林逐帧异常检测: fit(健康日志) → score(任意日志)"""

    def __init__(self, healthy_ate: float = HEALTHY_ATE,
                 contamination: float = CONTAMINATION, seed: int = 0,
                 n_estimators: int = 200, max_samples: int = 256):
        self.healthy_ate = healthy_ate
        self.contamination = contamination
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.iforest = None
        self.thr_ = None
        self.train_info_ = {}

    # ------------------------------------------------------------------
    @staticmethod
    def channels(traj) -> np.ndarray:
        """(n, 10) 逐帧通道: 基础 8 通道 + 通道内鲁棒 z (jerk/角速度)。
        树模型对量纲不敏感, 无需标准化; 重尾通道 (1,2,3) 做 log1p。"""
        sig = frame_signals(traj)
        z_jerk = _robust_z(sig[:, 2])
        z_ang = _robust_z(sig[:, 3])
        return np.column_stack([sig, z_jerk, z_ang])

    @staticmethod
    def _prep(X: np.ndarray) -> np.ndarray:
        X = X.copy()
        X[:, 1] = np.log1p(np.clip(X[:, 1], 0, None))   # |accel|
        X[:, 2] = np.log1p(np.clip(X[:, 2], 0, None))   # |jerk|
        X[:, 3] = np.log1p(np.clip(X[:, 3], 0, None))   # 角速度
        return X

    # ------------------------------------------------------------------
    def fit(self, trajs: list) -> "FrameAnomalyModel":
        """trajs: 健康日志的 Trajectory 列表"""
        from sklearn.ensemble import IsolationForest

        rng = np.random.default_rng(self.seed)
        Xs = [self._prep(self.channels(t)) for t in trajs]
        X = np.concatenate(Xs, axis=0)
        if len(X) > MAX_TRAIN_FRAMES:
            idx = rng.choice(len(X), MAX_TRAIN_FRAMES, replace=False)
            X = X[idx]
        self.iforest = IsolationForest(
            n_estimators=self.n_estimators, max_samples=self.max_samples,
            random_state=self.seed, n_jobs=-1).fit(X)
        # 异常分 = -score_samples (越高越异常); 阈值取训练分布的高分位
        scores = -self.iforest.score_samples(X)
        self.thr_ = float(np.quantile(scores, 1.0 - self.contamination))
        self.train_info_ = dict(n_logs=len(trajs), n_frames=int(len(X)),
                                healthy_ate=self.healthy_ate,
                                contamination=self.contamination,
                                n_estimators=self.n_estimators,
                                max_samples=self.max_samples)
        return self

    # ------------------------------------------------------------------
    def score(self, traj):
        """返回 (逐帧异常分, 逐帧异常标记)"""
        X = self._prep(self.channels(traj))
        scores = -self.iforest.score_samples(X)
        return scores, scores > self.thr_

    def inspect(self, traj) -> dict:
        """巡检一条日志: 异常率 / 异常时段 (含峰值分) / 分数摘要"""
        scores, flags = self.score(traj)
        t = traj.t
        rate = float(np.mean(flags))
        segs = self._segments(t, flags, scores)
        return dict(rate=rate, n_segs=len(segs), segs=segs,
                    score_max=float(scores.max()), score_mean=float(scores.mean()))

    @staticmethod
    def _segments(t, flags, scores, min_sec=MIN_SEG_SEC, gap=MERGE_GAP_SEC):
        """连续异常帧 → 时段 (最短 min_sec, 间隔 <gap 合并)"""
        idx = np.flatnonzero(flags)
        if len(idx) == 0:
            return []
        rate = np.median(np.diff(t)) if len(t) > 1 else 0.1
        min_n = max(int(min_sec / max(rate, 1e-3)), 1)
        gap_n = max(int(gap / max(rate, 1e-3)), 1)
        runs, s, p = [], idx[0], idx[0]
        for k in idx[1:]:
            if k - p <= gap_n:
                p = k
                continue
            runs.append((s, p)); s = p = k
        runs.append((s, p))
        out = []
        for a, b in runs:
            if b - a + 1 >= min_n:
                j = a + int(np.argmax(scores[a:b + 1]))
                out.append((float(t[a]), float(t[b]), float(scores[j])))
        return out

    # ------------------------------------------------------------------
    def save(self, path: str = ANOMALY_MODEL_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(dict(iforest=self.iforest, thr=self.thr_,
                             healthy_ate=self.healthy_ate,
                             contamination=self.contamination,
                             train_info=self.train_info_), f)

    @classmethod
    def load(cls, path: str = ANOMALY_MODEL_PATH) -> "FrameAnomalyModel":
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"未找到异常检测模型 {path}。请先运行: python src/vio_diagnosis/train_anomaly.py")
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = cls(healthy_ate=d["healthy_ate"], contamination=d["contamination"])
        obj.iforest, obj.thr_, obj.train_info_ = d["iforest"], d["thr"], d["train_info"]
        return obj


# ======================================================================
# 评估: LOSO 按场景留一 (与 GBDT 相同的防泄漏协议)
# ======================================================================
def loso_evaluate(logs: list, **model_kw) -> dict:
    """
    logs: [{'scene','ate','traj'}, ...]  (带标签的训练日志)
    每折: 用其他场景的健康日志重新训练 → 对留出场景的每条日志算异常率。
    model_kw: 透传给 FrameAnomalyModel (n_estimators / max_samples 等)。
    返回 (ate, rate) 序列与汇总指标 —— 检验"异常率能否区分日志好坏"。
    """
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    scenes = sorted({l["scene"] for l in logs})
    pairs = []
    for sc in scenes:
        tr = [l["traj"] for l in logs
              if l["scene"] != sc and l["ate"] is not None
              and l["ate"] <= HEALTHY_ATE]
        if not tr:
            continue
        m = FrameAnomalyModel(**model_kw).fit(tr)
        for l in logs:
            if l["scene"] == sc and l["ate"] is not None:
                pairs.append((l["ate"], m.inspect(l["traj"])["rate"]))

    ate = np.array([p[0] for p in pairs])
    rate = np.array([p[1] for p in pairs])
    rho = float(spearmanr(rate, ate).statistic)
    # AUC: 退化日志 (ATE≥0.3) vs 健康日志 (ATE≤0.15), 中间带排除
    d = (ate >= 0.30); h = (ate <= 0.15)
    auc = float(roc_auc_score(d[d | h], rate[d | h])) if (d.any() and h.any()) else float("nan")
    # 健康日志误报率 (巡检最关心: 正常日志被标记为异常的比例, 阈值 rate>0.05)
    fp = float(np.mean(rate[h] > 0.05)) if h.any() else float("nan")
    return dict(n=len(pairs), n_scenes=len(scenes), spearman=rho, auc=auc,
                healthy_false_alarm=fp, pairs=pairs)
