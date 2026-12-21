# -*- coding: utf-8 -*-
"""
VIO 定位健康小模型
==================
思路:
    特征 (全部无真值, 见 features.py)
        → GradientBoosting 回归器 预测 log(ATE_RMSE)
        → 校准映射为 0-100 健康分 + 分级标签。

训练标签来自数据集约定: 文件名即该轨迹的 ATE RMSE (米)。
推理阶段只需要轨迹本身, 完全不需要真值 —— 模型学到的是
"退化轨迹在五类无真值指标上的统计指纹"。

模型很小 (几百棵深度 3 的树), 训练 < 2s, 适合随包分发。
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .features import FEATURE_DESC

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "vio_health_gbdt.pkl")

# 健康分映射锚点 (ATE, 米): 分数随 ATE 对数线性下降
ATE_LO, ATE_HI = 0.05, 1.0   # ATE<=0.05 → 100 分; ATE>=1.0 → 0 分

GRADES = [
    (75, "健康", "🟢"),
    (55, "良好", "🟢"),
    (40, "轻微退化", "🟡"),
    (25, "明显退化", "🟠"),
    (-1, "严重退化", "🔴"),
]


def ate_to_health_score(ate: float) -> float:
    """ATE RMSE → 0-100 健康分 (对数线性, 有界)"""
    if not np.isfinite(ate) or ate <= 0:
        return 0.0
    x = (np.log(ATE_HI) - np.log(ate)) / (np.log(ATE_HI) - np.log(ATE_LO))
    return float(np.clip(x, 0.0, 1.0) * 100.0)


def health_grade(score: float):
    """健康分 → (等级名, 图标)"""
    for th, name, icon in GRADES:
        if score >= th:
            return name, icon
    return GRADES[-1][1], GRADES[-1][2]


@dataclass
class HealthReport:
    """单条轨迹的健康诊断结果"""

    score: float                      # 健康分 0-100
    score_lo: float                   # 不确定度下界 (分位模型)
    score_hi: float                   # 不确定度上界
    ate_pred: float                   # 预测 ATE RMSE (米)
    ate_pred_lo: float
    ate_pred_hi: float
    grade: str
    icon: str
    feature_values: dict = field(default_factory=dict)
    top_factors: list = field(default_factory=list)   # [(特征名, 贡献分)]
    notes: list = field(default_factory=list)          # 规则式提示 (可解释性兜底)


class HealthModel:
    """封装: 特征列对齐 + 三个 GBR (中位数 + 两个分位) + 健康分映射"""

    def __init__(self):
        self.model = None
        self.model_lo = None
        self.model_hi = None
        self.feature_names: list = []
        self.cv_metrics: dict = {}
        self.test_metrics: dict = {}   # 独立测试集 (test/) 评估结果
        self.train_info: dict = {}

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y_log_ate: np.ndarray, feature_names: list):
        from sklearn.ensemble import GradientBoostingRegressor

        self.feature_names = list(feature_names)
        common = dict(n_estimators=400, max_depth=3, learning_rate=0.04,
                      subsample=0.9, min_samples_leaf=4, random_state=0)
        self.model = GradientBoostingRegressor(loss="squared_error", **common).fit(X, y_log_ate)
        # 分位模型用于不确定度
        self.model_lo = GradientBoostingRegressor(loss="quantile", alpha=0.15, **common).fit(X, y_log_ate)
        self.model_hi = GradientBoostingRegressor(loss="quantile", alpha=0.85, **common).fit(X, y_log_ate)
        return self

    def predict_log_ate(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    # ------------------------------------------------------------------
    def diagnose(self, feature_values: dict) -> HealthReport:
        """
        从特征 dict 生成完整诊断报告。
        :param feature_values: extract_features() 的输出
        """
        x = np.array([[float(feature_values.get(k, 0.0)) for k in self.feature_names]])
        log_lo = float(self.model_lo.predict(x)[0])
        log_mid = float(self.model.predict(x)[0])
        log_hi = float(self.model_hi.predict(x)[0])

        ate = float(np.exp(log_mid))
        ate_lo = float(np.exp(min(log_lo, log_mid)))
        ate_hi = float(np.exp(max(log_hi, log_mid)))

        score = ate_to_health_score(ate)
        score_lo = ate_to_health_score(ate_hi)   # ATE 越大分越低
        score_hi = ate_to_health_score(ate_lo)

        grade, icon = health_grade(score)

        # 可解释性: 排列重要度 × 该样本特征的“异常方向”
        top = self.explain(x, feature_values)
        notes = rule_based_notes(feature_values)

        return HealthReport(
            score=score, score_lo=score_lo, score_hi=score_hi,
            ate_pred=ate, ate_pred_lo=ate_lo, ate_pred_hi=ate_hi,
            grade=grade, icon=icon,
            feature_values=feature_values,
            top_factors=top, notes=notes,
        )

    # ------------------------------------------------------------------
    def explain(self, x: np.ndarray, feature_values: dict, top_k: int = 6) -> list:
        """
        近似归因: 对每个特征做单点扰动, 观测预测健康分的变化。
        返回 [(名称, 分数变化)] —— 负值表示该特征拉低了健康分。
        """
        if self.model is None:
            return []
        base = self.model.predict(x)[0]
        out = []
        rng_medians = getattr(self, "_train_medians", None)
        for j, name in enumerate(self.feature_names):
            x_p = x.copy()
            replace = rng_medians[j] if rng_medians is not None else 0.0
            x_p[0, j] = replace
            delta = float(self.model.predict(x_p)[0] - base)  # log(ate) 变化
            desc = FEATURE_DESC.get(name, name)
            out.append((desc, -delta))  # 转成"对健康分的贡献方向"
        out.sort(key=lambda p: p[1])
        return out[:top_k]

    # ------------------------------------------------------------------
    def save(self, path: str = MODEL_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "model_lo": self.model_lo,
                "model_hi": self.model_hi,
                "feature_names": self.feature_names,
                "cv_metrics": self.cv_metrics,
                "test_metrics": getattr(self, "test_metrics", {}),
                "train_info": self.train_info,
                "_train_medians": getattr(self, "_train_medians", None),
            }, f)

    @classmethod
    def load(cls, path: str = MODEL_PATH) -> "HealthModel":
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"未找到健康模型 {path}。\n请先运行训练: python src/vio_diagnosis/train.py")
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = cls()
        obj.model, obj.model_lo, obj.model_hi = d["model"], d["model_lo"], d["model_hi"]
        obj.feature_names = d["feature_names"]
        obj.cv_metrics = d.get("cv_metrics", {})
        obj.test_metrics = d.get("test_metrics", {})
        obj.train_info = d.get("train_info", {})
        obj._train_medians = d.get("_train_medians")
        return obj


# ======================================================================
# 规则式提示 (模型之外的可解释兜底, 对应用户的五类指标)
# ======================================================================
def rule_based_notes(feats: dict) -> list:
    notes = []
    if feats.get("quat_sign_flip_rate", 0) > 0.01:
        notes.append(f"④ 检测到 {feats['quat_sign_flip_rate']*100:.1f}% 相邻四元数符号翻转 "
                     f"(双覆盖未处理), 角速度计算可能受污染。")
    if feats.get("quat_norm_err_max", 0) > 1e-3:
        notes.append(f"④ 四元数模长偏差达 {feats['quat_norm_err_max']:.2e}, 姿态数值质量欠佳。")
    if feats.get("jerk_spike_rate", 0) > 0.02:
        notes.append(f"① {feats['jerk_spike_rate']*100:.1f}% 样本出现非物理加加速度尖峰, "
                     f"疑似跟踪丢失-重定位或尺度突变。")
    if feats.get("ang_spike_rate", 0) > 0.02:
        notes.append(f"② 角速度出现 {feats['ang_spike_rate']*100:.1f}% 尖峰, 姿态估计存在跳变。")
    if feats.get("ang_freeze_fraction", 0) > 0.10:
        notes.append(f"② {feats['ang_freeze_fraction']*100:.0f}% 时间在移动中姿态冻结, "
                     f"疑似姿态估计失效/仅靠外推。")
    if feats.get("cons_forward_p20", 1) < 0.15:
        notes.append(f"③ 速度方向与机体朝向长期不一致 (对齐度P20={feats['cons_forward_p20']:.2f}), "
                     f"位置与姿态估计之一可能出错。")
    if feats.get("cons_breakdown_rate", 0) > 0.3:
        notes.append(f"③ {feats['cons_breakdown_rate']*100:.0f}% 时间一致性崩坏, 运动学自洽性差。")
    if feats.get("static_coverage", 0) > 0.05:
        if feats.get("static_pos_drift_max", 0) > 0.05:
            notes.append(f"⑤ 静止段位置仍在漂移 ({feats['static_pos_drift_max']*100:.1f} cm/s), "
                         f"强烈的位置退化信号。")
        if feats.get("static_att_drift_max", 0) > 0.02:
            notes.append(f"⑤ 静止段姿态仍在漂移 ({np.degrees(feats['static_att_drift_max']):.1f} °/s), "
                         f"强烈的姿态退化信号。")
    if not notes:
        notes.append("五类无真值指标均未触发明显异常阈值。")
    return notes
