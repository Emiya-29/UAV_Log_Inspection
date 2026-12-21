# -*- coding: utf-8 -*-
"""
VIO 定位健康诊断 (vio_diagnosis)
================================
基于 VIO 输出的位姿轨迹 (timestamp + xyz + 四元数), 无需真值即可:
    - 提取五类健康指标 (jerk / 角速度连续性 / 运动学一致性 / 四元数质量 / 静止段自检);
    - 小模型 (GBDT) 预测定位健康分 0-100 与分级;
    - 在时间轴上定位退化时段并归因。

快速上手::

    from vio_diagnosis.traj_io import load_trajectory
    from vio_diagnosis.features import extract_features
    from vio_diagnosis.health_model import HealthModel
    from vio_diagnosis.localize import DegradationLocalizer

    traj = load_trajectory("path/to/traj.txt")     # 支持 TUM txt/csv
    feats = extract_features(traj)
    model = HealthModel.load()
    report = model.diagnose(feats)                  # 健康分 + 分级 + 归因
    segs = DegradationLocalizer(traj).segments()    # 退化时段列表
"""

from .traj_io import Trajectory, load_trajectory, load_raw, scan_dataset, parse_dataset_path
from .features import extract_features, FEATURE_DESC
from .health_model import HealthModel, HealthReport, ate_to_health_score, health_grade
from .localize import DegradationLocalizer, DegradedSegment

__all__ = [
    "Trajectory", "load_trajectory", "load_raw", "scan_dataset", "parse_dataset_path",
    "extract_features", "FEATURE_DESC",
    "HealthModel", "HealthReport", "ate_to_health_score", "health_grade",
    "DegradationLocalizer", "DegradedSegment",
]
