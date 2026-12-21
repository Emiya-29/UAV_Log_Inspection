# -*- coding: utf-8 -*-
"""
Streamlit UI: VIO 定位健康诊断页
=================================
在 app.py 中调用::

    from vio_diagnosis.app_ui import render_vio_sidebar, render_vio_main

布局:
    - render_vio_sidebar: data/ 目录三级选择器 (方法/场景/文件) + 上传
    - render_vio_main:    单文件诊断 (健康分仪表盘 + 退化时间线 + 归因)
                          批量体检   (整个数据集的健康排行榜)
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vio_diagnosis.traj_io import load_trajectory, scan_dataset, parse_dataset_path  # noqa: E402
from vio_diagnosis.features import extract_features  # noqa: E402
from vio_diagnosis.health_model import HealthModel  # noqa: E402
from vio_diagnosis.localize import DegradationLocalizer, SEG_Z_THR  # noqa: E402
from vio_diagnosis.anomaly_model import FrameAnomalyModel  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

GRADE_COLOR = {"健康": "green", "良好": "#3d8f3d", "轻微退化": "orange",
               "明显退化": "orangered", "严重退化": "red"}

# GBDT 特征名前缀 → 物理退化原因 (特征归因翻译成人话)
_CAUSE_MAP = [
    ("①", "位置平滑度异常: 特征跟踪丢失-重定位 / 尺度突变 / 高频振动"),
    ("②", "姿态通道异常: 姿态跳变 / IMU 零偏或标定误差 / 姿态估计失效"),
    ("③", "运动学一致性崩坏: 位置与姿态估计解耦 / 偏航漂移"),
    ("④", "四元数数值质量问题: 双覆盖符号处理 / 输出异常值"),
    ("⑤", "静止段漂移: 陀螺/加计零偏 / 慢漂移"),
    ("高度", "垂直激励不足: 尺度不可观, 高度通道漂移"),
]


# ======================================================================
# 退化模式分析: 突变型 / 噪声型(整体抬高) / 渐进型(趋势) / 健康
# ======================================================================
# 判据阈值 (本机实测校准): 健康日志 NN 异常分基线 ≈ 0.10× 告警阈值,
# 均匀退化型 ≈ 0.5×, 故 0.25× 为分界; 规则 z 是相对量, 整体抬高会被
# 鲁棒归一化吸收 (实测健康/退化 baseZ 几乎相同), 只有模型基线能感知。
NOISE_BASE_N = 0.25      # 异常分基线 (×告警阈值) 超过此值 → 噪声型/整体抬高
NOISE_BASE_N_STRONG = 0.45
TREND_RHO = 0.40         # |Spearman(异常分, 时间)| 超过此值 → 存在趋势
TREND_RATIO = 1.5        # 末段/首段中位数倍数


def _factor_causes(report_d: dict) -> list:
    """GBDT top 因子 → 候选物理原因 (按特征类别前缀映射)"""
    causes = []
    for name, _ in report_d.get("top_factors", [])[:5]:
        for key, text in _CAUSE_MAP:
            if key in name and text not in causes:
                causes.append(text)
                break
    return causes


def _degradation_pattern_analysis(ts: dict, segs_d: list, report_d: dict) -> dict:
    """判定整条日志的异常模式类型, 附证据数值与候选物理原因。

    规则引擎只检测短时尖峰 (突变型); 整体均匀抬高与渐进趋势由
    神经网络异常分的基线/趋势判定 —— 两种互补的"发现异常"视角。
    """
    nm = ts.get("nmodel")
    t = np.asarray(ts["t"], dtype=float)
    rate = ts.get("nrate")
    grade_score = report_d.get("score", 100.0)
    patterns = []

    base_n = float(np.median(nm)) if nm is not None else None

    # 1) 突变型: 规则引擎检出的短时尖峰时段。
    #    是否构成"退化"要结合整体评级: 评级健康时只是短暂扰动。
    if segs_d:
        peak = max(s["peak_z"] for s in segs_d)
        brief = grade_score >= 60
        patterns.append(dict(
            kind="突变型 (短暂扰动)" if brief else "突变型", ok=brief,
            detail=(f"检出 {len(segs_d)} 个短时尖峰段 (峰值 z={peak:.1f}), "
                    f"整体评级健康 → 判定为短暂扰动而非持续退化"
                    if brief else
                    f"检出 {len(segs_d)} 个突变时段 (峰值 z={peak:.1f}), "
                    f"且整体评级异常 ({grade_score:.0f} 分), 时段见下表"),
            causes=["特征跟踪丢失-重定位", "尺度突变", "姿态跳变"]))

    # 2) 噪声型 / 整体抬高: 模型异常分基线异常偏高但无突变尖峰
    if base_n is not None and base_n >= NOISE_BASE_N:
        sev = "明显" if base_n >= NOISE_BASE_N_STRONG else "轻度"
        patterns.append(dict(
            kind=f"噪声型·整体抬高 ({sev})", ok=False,
            detail=f"异常分基线 = 告警阈值的 {base_n:.2f}× (健康日志典型 ≈0.10×), "
                   f"全程均匀偏高、无突变尖峰 —— 规则 z 为相对量感知不到这类退化",
            causes=["特征跟踪质量整体下降 (弱纹理/光照不足/运动模糊)",
                    "IMU 噪声增大或标定误差",
                    "运动激励过强 (高频振动)"]))

    # 3) 渐进型: 异常分随时间持续走高/走低 (非平稳)
    if nm is not None and len(nm) > 60:
        rho = float(spearmanr(nm, t).statistic)
        k = max(len(nm) // 3, 1)
        first, last = float(np.median(nm[:k])), float(np.median(nm[-k:]))
        ratio = last / max(first, 1e-6)
        if abs(rho) >= TREND_RHO and (ratio >= TREND_RATIO or ratio <= 1.0 / TREND_RATIO):
            up = rho > 0
            patterns.append(dict(
                kind="渐进型漂移 (趋势)", ok=False,
                detail=f"异常分随时间持续{'上升' if up else '下降'} "
                       f"(趋势 ρ={rho:+.2f}, 末段基线为首段 {ratio:.1f}×)",
                causes=["零偏/尺度/偏航慢漂移累积, 退化在发展" if up else
                        "前段初始化不稳定, 后段逐渐收敛"]))

    # 4) 兜底: 无上述模式
    if not patterns:
        rate_ok = rate is None or rate <= 0.05
        patterns.append(dict(
            kind="未见明显异常" if rate_ok else "帧级尖峰型 (基线正常)",
            ok=rate_ok,
            detail=(f"异常分基线 {base_n:.2f}× 告警阈值, 逐帧异常率 {rate*100:.2f}%"
                    if rate is not None and base_n is not None else "无模型打分数据"),
            causes=[] if rate_ok else ["局部跟踪丢失 / 瞬时扰动 (基线正常, 尖峰超阈值)"]))

    return dict(patterns=patterns, factor_causes=_factor_causes(report_d),
                base_n=base_n)


# ======================================================================
# 缓存封装
# ======================================================================
@st.cache_resource(show_spinner=False)
def _load_model():
    return HealthModel.load()


@st.cache_resource(show_spinner=False)
def _load_anomaly():
    """逐帧日志异常检测模型 (浅层基线); 未训练时返回 None (UI 优雅降级)"""
    try:
        return FrameAnomalyModel.load()
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner=False)
def _load_neural():
    """神经网络逐帧异常检测模型 (Transformer-AE); 未训练时返回 None (优雅降级)"""
    try:
        from vio_diagnosis.neural_anomaly import TransformerAE
        return TransformerAE.load()
    except Exception:
        return None


@st.cache_data(show_spinner="正在提取五类无真值健康指标...")
def _diagnose_cached(path: str, _mtime: float) -> dict:
    traj = load_trajectory(path)
    feats = extract_features(traj)
    report = _load_model().diagnose(feats)
    loc = DegradationLocalizer(traj)
    segs = loc.segments()
    phases = loc.phase_analysis()
    meta = parse_dataset_path(path)

    phase_report = None
    if report.score < 60 and len(segs) <= 2 and phases:
        worst = [p for p in phases if p["worst"]]
        names = {"jerk": "位置突变/抖动", "ang": "姿态异常", "cons": "一致性崩坏"}
        if worst:
            phase_report = dict(
                desc="未发现突变型退化时段, 但存在渐进式退化相位:",
                phases=[dict(t0=round(p["t0"], 1), t1=round(p["t1"], 1),
                             level=round(p["mean_composite"], 1),
                             dominant=names[p["dominant"]]) for p in worst])
        else:
            phase_report = dict(desc="退化水平全程均匀 (整体性退化, 如持续尺度/偏航漂移)", phases=[])

    # 时间序列 (抽稀到 ~1500 点以内)
    n = len(traj.t)
    step = max(n // 1500, 1)
    ts = dict(
        t=traj.t[::step],
        jerk=loc.signals["jerk_raw"][::step],
        ang=np.degrees(loc.signals["ang_raw"][::step]),
        fwd=loc.signals["cons_raw"][::step],
        speed=loc.signals["speed"][::step],
        composite=loc.composite[::step],
        x=traj.pos[::step, 0], y=traj.pos[::step, 1], z=traj.pos[::step, 2],
    )

    # 逐帧异常检测模型: IsolationForest (浅层) + Transformer-AE (神经网络主力)。
    # 两条模型曲线统一按各自告警阈值归一 (score/thr, >1 即异常帧), 便于同轴对比。
    ts["amodel"] = None
    ts["arate"] = None
    ts["nmodel"] = None
    ts["nrate"] = None
    try:
        am = _load_anomaly()
        if am is not None:
            scores, flags = am.score(traj)
            ts["amodel"] = (scores / am.thr_)[::step]
            ts["arate"] = float(np.mean(flags))
    except Exception:
        pass
    try:
        nm = _load_neural()
        if nm is not None:
            nscores, nflags = nm.score(traj)
            ts["nmodel"] = (nscores / nm.thr_)[::step]
            ts["nrate"] = float(np.mean(nflags))
    except Exception:
        pass

    # 注意: st.cache_data 用 pickle 序列化返回值, 全部转为纯 dict/list/标量,
    # 不携带任何自定义类实例 (dataclass 在模块热重载后可能无法按引用 pickle)。
    report_d = dict(
        score=float(report.score), score_lo=float(report.score_lo),
        score_hi=float(report.score_hi),
        ate_pred=float(report.ate_pred), ate_pred_lo=float(report.ate_pred_lo),
        ate_pred_hi=float(report.ate_pred_hi),
        grade=report.grade, icon=report.icon,
        top_factors=[(str(a), float(b)) for a, b in report.top_factors],
        notes=[str(x) for x in report.notes],
    )
    segs_d = [dict(
        t_start=float(s.t_start), t_end=float(s.t_end),
        peak_z=float(s.peak_z), mean_z=float(s.mean_z),
        cause=s.cause, cause_detail=s.cause_detail,
    ) for s in segs]

    # 退化模式分析 (突变型/噪声型/渐进型 + 候选原因)
    try:
        pattern = _degradation_pattern_analysis(ts, segs_d, report_d)
    except Exception:
        pattern = None

    return dict(meta=meta, report=report_d, segs=segs_d, phase_report=phase_report,
                pattern=pattern,
                ts=ts, file_path=path, traj_info=dict(
                    dur=float(traj.duration), path=float(traj.path_length),
                    n=int(traj.raw_n), order=traj.quat_order_detected,
                    rate=float(traj.rate)))


@st.cache_data(show_spinner="批量体检中 (首次较慢, 之后缓存)...", max_entries=2)
@st.cache_data(show_spinner="正在独立测试集上评估模型...")
def _test_evaluate(base_dir: str, _model_mtime: float):
    """在 test/ 独立测试集上评估 (从未参与训练); 返回 (metrics dict, DataFrame)"""
    from .evaluate import evaluate_on
    test_dir = os.path.join(base_dir, "test")
    m, df, _skipped = evaluate_on(_load_model(), test_dir)
    return m, df


def _batch_diagnose(paths, mtimes) -> pd.DataFrame:
    from .report import build_rows
    return build_rows(list(paths))


# ======================================================================
# 侧栏
# ======================================================================
def render_vio_sidebar(base_dir: str):
    """返回用户选择的轨迹文件路径 (或 None)"""
    st.sidebar.markdown("---")
    st.sidebar.subheader("🩺 VIO 运行日志")

    uploaded = st.sidebar.file_uploader(
        "上传 VIO 轨迹 (.txt / .csv)",
        type=["txt", "csv"],
        help="8 列: timestamp tx ty tz qx qy qz qw (四元数约定自动检测)")

    data_dir = os.path.join(base_dir, "data")
    if os.path.isdir(data_dir):
        opts = scan_dataset(data_dir)
        labels = [os.path.relpath(p, data_dir) for p in opts]
        if labels:
            sel = st.sidebar.selectbox("或从 data/ 目录选择:", labels)
            folder_path = os.path.join(data_dir, sel)
        else:
            folder_path = None
            st.sidebar.caption("data/ 目录暂无 .txt/.csv 轨迹")
    else:
        folder_path = None

    if uploaded is not None:
        tmp = os.path.join("/tmp/opencode", f"vio_upload_{uploaded.name}")
        os.makedirs("/tmp/opencode", exist_ok=True)
        with open(tmp, "wb") as f:
            f.write(uploaded.getvalue())
        return tmp
    return folder_path


# ======================================================================
# 主界面
# ======================================================================
def render_vio_main(path: str, base_dir: str):
    st.title("🩺 VIO 运行日志巡检与诊断")
    st.caption("输入: VIO 输出位姿轨迹 (timestamp + xyz + 四元数) · 无需真值 · "
               "指标: ①Jerk平滑度 ②角速度连续性 ③运动学一致性 ④四元数质量 ⑤静止段自检")

    try:
        model = _load_model()
    except FileNotFoundError as e:
        st.error(str(e))
        st.code("python src/vio_diagnosis/train.py", language="bash")
        return

    if not path:
        st.info("请在左侧上传 VIO 运行日志 (轨迹 .txt/.csv), 或从 data/ 目录选择。")
        _render_batch(base_dir)
        return

    try:
        res = _diagnose_cached(path, os.path.getmtime(path))
    except Exception as e:
        st.error(f"轨迹解析失败: {e}")
        return

    meta, rep = res["meta"], res["report"]
    info = res["traj_info"]

    if meta["is_error_file"]:
        st.warning("⚠ 该文件被评估流程标记为 **error (失败运行)**。以下为模型对其轨迹特征的判断; "
                   "纯平移慢漂移不破坏内部一致性, 是无真值指标的原理性盲区, 建议结合外部锚点复核。")

    tab_single, tab_batch = st.tabs(["📋 单文件诊断", "🗂 批量体检"])
    with tab_single:
        _render_single(res)
    with tab_batch:
        _render_batch(base_dir)


# ----------------------------------------------------------------------
def _render_single(res: dict):
    meta, rep = res["meta"], res["report"]
    info, ts, segs = res["traj_info"], res["ts"], res["segs"]

    # ---------- 顶部: 仪表盘 ----------
    import plotly.graph_objects as go

    c_gauge, c_metrics = st.columns([1, 2.2])
    with c_gauge:
        color = GRADE_COLOR.get(rep["grade"], "gray")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=rep["score"],
            number={"suffix": " / 100", "font": {"size": 40, "color": color}},
            title={"text": f"{rep['icon']} {rep['grade']}", "font": {"size": 20, "color": color}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color, "thickness": 0.3},
                "steps": [
                    {"range": [0, 25], "color": "rgba(255,0,0,0.12)"},
                    {"range": [25, 40], "color": "rgba(255,140,0,0.12)"},
                    {"range": [40, 55], "color": "rgba(255,215,0,0.12)"},
                    {"range": [55, 75], "color": "rgba(144,238,144,0.15)"},
                    {"range": [75, 100], "color": "rgba(0,180,0,0.18)"}],
                "threshold": {"line": {"color": "gray", "width": 2},
                              "thickness": 0.8, "value": rep["score_hi"]},
            }))
        fig.update_layout(height=280, margin=dict(l=25, r=25, t=60, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c_metrics:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("预测 ATE (RMSE)", f"{rep['ate_pred']:.3f} m",
                  f"真值 {meta['ate']:.3f}" if meta["ate"] is not None else None)
        k2.metric("不确定度区间", f"{rep['ate_pred_lo']:.2f} ~ {rep['ate_pred_hi']:.2f} m")
        k3.metric("退化占比", f"{float(np.mean(res['ts']['composite'] > SEG_Z_THR)) * 100:.1f}%")
        k4.metric("轨迹", f"{info['dur']:.0f}s / {info['path']:.0f}m / {info['n']}帧")
        st.caption(f"文件: `{res['file_path']}`")
        st.caption(f"四元数约定自动检测: **{info['order']}** · 重采样 {info['rate']:.0f} Hz")

    # ---------- 归因 ----------
    col_a, col_b = st.columns([1.1, 1])
    with col_a:
        st.markdown("**主要退化因子** (负值 = 拉低健康分)")
        if rep["top_factors"]:
            df_f = pd.DataFrame(rep["top_factors"], columns=["指标", "对健康分的贡献"])
            fig_f = go.Figure(go.Bar(
                x=df_f["对健康分的贡献"], y=df_f["指标"], orientation="h",
                marker_color=["orangered" if v < 0 else "seagreen" for v in df_f["对健康分的贡献"]]))
            fig_f.update_layout(height=260, margin=dict(l=0, r=10, t=0, b=0),
                                xaxis_title="贡献 (log-ATE 反向)")
            st.plotly_chart(fig_f, use_container_width=True)
    with col_b:
        st.markdown("**规则式提示** (阈值触发)")
        for n in rep["notes"]:
            st.markdown(f"- {n}")

    # ---------- 时间线 ----------
    st.markdown("---")
    st.subheader("巡检时间线 (规则异常分 + 模型异常分)")
    fig_t = go.Figure()
    fig_t.add_trace(go.Scatter(
        x=ts["t"], y=ts["composite"], name="规则综合异常分 (z)",
        line=dict(color="indianred", width=1.2), fill="tozeroy",
        fillcolor="rgba(205,92,92,0.15)"))
    has_amodel = ts.get("amodel") is not None
    has_nmodel = ts.get("nmodel") is not None
    if has_amodel:
        fig_t.add_trace(go.Scatter(
            x=ts["t"], y=ts["amodel"], name="IForest 异常分 (浅层)",
            yaxis="y2", line=dict(color="mediumpurple", width=1.2)))
    if has_nmodel:
        fig_t.add_trace(go.Scatter(
            x=ts["t"], y=ts["nmodel"], name="Transformer-AE 异常分 (神经网络)",
            yaxis="y2", line=dict(color="darkorange", width=1.5)))
    fig_t.add_hline(y=SEG_Z_THR, line_dash="dash", line_color="red",
                    annotation_text=f"退化阈值 z={SEG_Z_THR:.0f}")
    try:
        fig_t.add_hline(y=1.0, line_dash="dot", line_color="orange",
                        annotation_text="模型告警线 (×1)",
                        annotation_font_size=9, yaxis="y2")
    except Exception:
        pass
    for s in segs[:10]:
        fig_t.add_vrect(x0=s["t_start"], x1=s["t_end"], fillcolor="rgba(255,0,0,0.18)",
                        line_width=0, annotation_text=f"{s['cause']}",
                        annotation_font_size=9, annotation_position="top left")
    ph = res["phase_report"]
    if ph:
        for p in ph["phases"]:
            fig_t.add_vrect(x0=p["t0"], x1=p["t1"], fillcolor="rgba(255,165,0,0.15)",
                            line_width=0)
    layout_extra = dict(yaxis2=dict(title="模型异常分 (÷告警阈值)", overlaying="y",
                                    side="right", showgrid=False)) \
        if (has_amodel or has_nmodel) else {}
    fig_t.update_layout(height=300, xaxis_title="时间 (s)", yaxis_title="综合异常分 (z)",
                        showlegend=(has_amodel or has_nmodel),
                        legend=dict(orientation="h", y=1.12),
                        margin=dict(l=10, r=10, t=30, b=10), **layout_extra)
    st.plotly_chart(fig_t, use_container_width=True)
    caps = []
    if ts.get("arate") is not None:
        caps.append(f"IsolationForest (浅层): 逐帧异常率 {ts['arate']*100:.2f}%"
                    + (" ⚠超5%" if ts["arate"] > 0.05 else ""))
    if ts.get("nrate") is not None:
        caps.append(f"Transformer-AE (神经网络): 逐帧异常率 {ts['nrate']*100:.2f}%"
                    + (" ⚠超5%" if ts["nrate"] > 0.05 else ""))
    if caps:
        st.caption("🔎 逐帧异常检测 (训练于健康日志画像, 告警阈值 5%): "
                   + " · ".join(caps))

    # ---------- 分指标时间序列 ----------
    with st.expander("📈 分指标时间序列 (Jerk / 角速度 / 前向对齐度)", expanded=False):
        from plotly.subplots import make_subplots
        fig_d = make_subplots(rows=3, shared_xaxes=True, row_heights=[1, 1, 1],
                              subplot_titles=("① |Jerk| (m/s³, 对数)", "② 角速度 (°/s)",
                                               "③ 前向对齐度 (0~1, 越低越差)"))
        fig_d.add_trace(go.Scatter(x=ts["t"], y=ts["jerk"], line=dict(width=1), name="jerk"), row=1, col=1)
        fig_d.update_yaxes(type="log", row=1, col=1)
        fig_d.add_trace(go.Scatter(x=ts["t"], y=ts["ang"], line=dict(width=1), name="ang"), row=2, col=1)
        fig_d.add_trace(go.Scatter(x=ts["t"], y=ts["fwd"], line=dict(width=1), name="fwd"), row=3, col=1)
        for s in segs[:10]:
            for r in (1, 2, 3):
                fig_d.add_vrect(x0=s["t_start"], x1=s["t_end"], fillcolor="rgba(255,0,0,0.12)",
                                line_width=0, row=r, col=1)
        fig_d.update_layout(height=560, showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_d, use_container_width=True)

    # ---------- 轨迹着色 (2D 俯视 / 3D 可旋转) ----------
    st.subheader("轨迹退化着色")
    m_view, m_color = st.columns([1, 1])
    view = m_view.radio("视角", ["三维 (可旋转)", "俯视 (2D)"], horizontal=True,
                        label_visibility="collapsed", key="traj_view")
    cmap = m_color.selectbox("着色维度", ["异常分", "高度 (z)", "时间 (s)"],
                             key="traj_color")
    color_scale = "RdYlGn_r"
    if cmap == "异常分":
        cvals = np.clip(ts["composite"], 0, 30)
        cbar_title = "异常分"
    elif cmap == "高度 (z)":
        cvals, cbar_title, color_scale = ts["z"], "高度 (m)", "Viridis"
    else:
        cvals, cbar_title, color_scale = ts["t"], "时间 (s)", "Rainbow"

    c_tr, c_info = st.columns([2.4, 1])
    with c_tr:
        if view.startswith("三维"):
            # --- 三维可旋转轨迹 ---
            fig_p = go.Figure(go.Scatter3d(
                x=ts["x"], y=ts["y"], z=ts["z"],
                mode="lines+markers",
                line=dict(color=cvals, colorscale=color_scale, width=5,
                          colorbar=dict(title=cbar_title, thickness=12)),
                marker=dict(size=2.2, color=cvals, colorscale=color_scale,
                            opacity=0.75),
                hovertemplate="x=%{x:.1f} y=%{y:.1f} z=%{z:.1f}<extra></extra>"))
            # 退化时段高亮 (红色粗线段)
            for s in segs[:10]:
                m = (ts["t"] >= s["t_start"]) & (ts["t"] <= s["t_end"])
                if m.any():
                    fig_p.add_trace(go.Scatter3d(
                        x=ts["x"][m], y=ts["y"][m], z=ts["z"][m],
                        mode="lines+markers",
                        line=dict(color="red", width=8),
                        marker=dict(size=4, color="red", symbol="x"),
                        name=f"{s['t_start']:.1f}s", showlegend=False))
            # 起点 / 终点标记
            fig_p.add_trace(go.Scatter3d(
                x=[ts["x"][0]], y=[ts["y"][0]], z=[ts["z"][0]], mode="markers",
                marker=dict(size=7, color="lime", symbol="diamond",
                            line=dict(color="black", width=1)),
                name="起点", showlegend=False))
            fig_p.add_trace(go.Scatter3d(
                x=[ts["x"][-1]], y=[ts["y"][-1]], z=[ts["z"][-1]], mode="markers",
                marker=dict(size=7, color="black", symbol="square"),
                name="终点", showlegend=False))
            fig_p.update_layout(
                height=560, margin=dict(l=0, r=0, t=10, b=0),
                scene=dict(
                    aspectmode="data",
                    xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="z (m)",
                    camera=dict(eye=dict(x=1.5, y=-1.6, z=0.9))))
            st.plotly_chart(fig_p, use_container_width=True)
            st.caption("🖱 左键拖拽旋转 · 滚轮缩放 · 右键平移 · ◆起点 ■终点 · 红色段=退化时段")
        else:
            # --- 2D 俯视 ---
            fig_p = go.Figure(go.Scatter(
                x=ts["x"], y=ts["y"], mode="markers+lines",
                marker=dict(color=cvals, colorscale=color_scale,
                            size=5, colorbar=dict(title=cbar_title)),
                line=dict(color="rgba(120,120,120,0.35)", width=1)))
            for s in segs[:10]:
                m = (ts["t"] >= s["t_start"]) & (ts["t"] <= s["t_end"])
                if m.any():
                    fig_p.add_trace(go.Scatter(
                        x=ts["x"][m], y=ts["y"][m], mode="markers",
                        marker=dict(color="red", size=7, symbol="x"),
                        name=f"{s['t_start']:.1f}s", showlegend=False))
            fig_p.update_layout(height=430, xaxis_title="x (m)", yaxis_title="y (m)",
                                yaxis_scaleanchor="x", yaxis_scaleratio=1,
                                margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_p, use_container_width=True)
    with c_info:
        pat = res.get("pattern")
        st.markdown("**退化时段** (按峰值排序)")
        if segs:
            df_s = pd.DataFrame([dict(
                时间=f"{s['t_start']:.1f}~{s['t_end']:.1f}s",
                峰值=round(s["peak_z"], 1), 原因=s["cause"]) for s in segs[:10]])
            st.dataframe(df_s, use_container_width=True, hide_index=True)
        elif pat and all(p["ok"] for p in pat["patterns"]):
            st.success("未检测到明显退化 ✅")
        else:
            st.info("未检测到**突变型**时段 (规则引擎仅覆盖短时尖峰); "
                    "整体型/渐进型异常见下方模式分析")

        # ---- 可能的退化原因分析 (模式判定 + 物理归因) ----
        if pat:
            st.markdown("**可能的退化原因分析**")
            for p in pat["patterns"]:
                icon = "✅" if p["ok"] else "⚠️"
                st.markdown(f"- {icon} **{p['kind']}** — {p['detail']}")
            causes = list(pat.get("factor_causes") or [])
            for p in pat["patterns"]:
                for c in p.get("causes") or []:
                    if c not in causes:
                        causes.append(c)
            if causes:
                st.caption("候选原因: " + " · ".join(causes[:6]))
            st.caption("💡 突变型=短时尖峰 (规则引擎检出); 噪声型=异常分基线整体抬高 "
                       "(弱纹理/IMU 噪声等, 由模型基线判定); 渐进型=异常分持续走高 "
                       "(漂移累积)。")
        if ph:
            st.markdown(f"**相位分析**: {ph['desc']}")
            for p in ph["phases"]:
                st.markdown(f"- {p['t0']:.0f}~{p['t1']:.0f}s · 主导: {p['dominant']}")


# ----------------------------------------------------------------------
def _render_batch(base_dir: str):
    st.subheader("🗂 数据集批量体检")
    data_dir = os.path.join(base_dir, "data")
    if not os.path.isdir(data_dir):
        st.info("未找到 data/ 目录。")
        return
    paths = scan_dataset(data_dir)
    if not paths:
        st.info("data/ 目录中没有 .txt/.csv 轨迹。")
        return

    # ---------- 独立测试集评估 (test/, 从未参与训练) ----------
    test_dir = os.path.join(base_dir, "test")
    if os.path.isdir(test_dir):
        st.markdown("---")
        st.subheader("🧪 独立测试集验证 (test/)")
        st.caption("test/ 中的轨迹**从未参与训练**, 在此评估模型对全新数据的准确性 "
                   "(要求文件名 = 真实 ATE RMSE)。")
        if st.button("▶ 在测试集上评估模型", key="test_run"):
            try:
                from .health_model import MODEL_PATH
                mt = os.path.getmtime(MODEL_PATH) if os.path.isfile(MODEL_PATH) else 0.0
                st.session_state["vio_test_res"] = _test_evaluate(base_dir, mt)
            except Exception as e:
                st.error(f"测试集评估失败: {e}")
        res = st.session_state.get("vio_test_res")
        if res:
            m, df_t = res
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("MAE (主指标)", f"{m['mae']:.3f} m")
            k2.metric("分级±1一致率", f"{m['band_adjacent_acc']*100:.0f}%")
            k3.metric("区间覆盖率", f"{m['interval_coverage']*100:.0f}%")
            k4.metric("平均偏差", f"{m['bias']:+.3f} m", "预测偏高" if m["bias"] > 0 else "预测偏低")
            k5.metric("测试轨迹数", f"{m['n']}")
            st.caption(f"测试标签 ATE 范围 {m['ate_true_min']:.3f}~{m['ate_true_max']:.3f} m · "
                       f"Spearman ρ={m['spearman']:+.2f} (标签范围窄, 排序指标仅供参考)")

            import plotly.graph_objects as go
            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(
                x=df_t["真实ATE"], y=df_t["预测ATE"], mode="markers",
                error_y=dict(type="data", symmetric=False,
                             array=df_t["区间上界"] - df_t["预测ATE"],
                             arrayminus=df_t["预测ATE"] - df_t["区间下界"],
                             color="rgba(120,120,120,0.45)", thickness=1),
                marker=dict(color=df_t["健康分"], colorscale="RdYlGn", size=10,
                            colorbar=dict(title="健康分")),
                text=df_t["场景"] + "/" + df_t["文件"],
                hovertemplate="%{text}<br>真实 %{x:.3f} · 预测 %{y:.3f}<extra></extra>"))
            lim = float(max(df_t["真实ATE"].max(), df_t["区间上界"].max())) * 1.1
            fig_t.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines",
                                       line=dict(dash="dash", color="gray"), showlegend=False))
            fig_t.update_layout(height=430, xaxis_title="真实 ATE (m)", yaxis_title="预测 ATE (m)",
                                title=f"独立测试集: 预测 vs 真实 ATE (n={m['n']}, 误差棒=预测区间)",
                                margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig_t, use_container_width=True)

            st.dataframe(df_t, use_container_width=True, hide_index=True, height=420)
            st.download_button("⬇ 下载测试集明细 (CSV)",
                               df_t.to_csv(index=False).encode("utf-8-sig"),
                               "vio_test_report.csv", "text/csv")

    if st.button("▶ 扫描并诊断全部轨迹", key="batch_run"):
        df = _batch_diagnose(tuple(paths), tuple(os.path.getmtime(p) for p in paths))
        st.session_state["vio_batch_df"] = df
    df = st.session_state.get("vio_batch_df")
    if df is None:
        st.caption(f"共 {len(paths)} 个轨迹文件。点击上方按钮开始批量诊断 (约 1 分钟, 结果会缓存)。")
        return

    dfv = df.copy()
    if "真实ATE" in dfv.columns and dfv["真实ATE"].notna().any():
        has_true = True
    else:
        has_true = False

    # 展示模型交叉验证泛化指标 (防泄漏分组)
    try:
        model = _load_model()
        cv = model.cv_metrics.get("by_bag", {})
        if cv:
            st.caption(f"模型泛化能力 (按飞行序列分组 CV): MAE={cv.get('mae', float('nan')):.3f} m · "
                       f"Spearman ρ={cv.get('spearman', float('nan')):.2f} · "
                       f"分级±1准确率={cv.get('band_adjacent_acc', float('nan'))*100:.0f}%")
    except Exception:
        pass

    show_cols = [c for c in ["方法", "场景", "文件", "健康分", "分级", "预测ATE", "真实ATE",
                             "巡检异常率", "NN异常率", "退化时段数", "退化占比", "时长s", "轨迹长m"]
                 if c in dfv.columns]
    st.dataframe(dfv[show_cols].sort_values("健康分"), use_container_width=True,
                 hide_index=True, height=480)

    csv = dfv.to_csv(index=False).encode("utf-8-sig")
    st.download_button("⬇ 下载完整报告 (CSV)", csv, "vio_health_report.csv", "text/csv")

    # ---------- 巡检报告 (周报) 生成 ----------
    st.markdown("---")
    st.subheader("📄 生成巡检报告 (周报)")
    st.caption("汇总本次批量巡检结果, 生成 Markdown 巡检报告: 总体健康状况 · "
               "逐帧异常检测 · 重点日志清单 · 退化时段 · 处理建议。")
    if st.button("▶ 生成巡检报告", key="gen_report"):
        from .report import render_report
        st.session_state["vio_report_md"] = render_report(dfv)
    md = st.session_state.get("vio_report_md")
    if md:
        with st.expander("📋 巡检报告预览 (Markdown)", expanded=True):
            st.markdown(md)
        st.download_button("⬇ 下载巡检报告 (.md)", md.encode("utf-8"),
                           "vio_巡检报告.md", "text/markdown")

    if has_true:
        import plotly.graph_objects as go
        df_ok = dfv[dfv["真实ATE"].notna() & dfv["预测ATE"].notna()]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_ok["真实ATE"], y=df_ok["预测ATE"], mode="markers",
            marker=dict(color=df_ok["健康分"], colorscale="RdYlGn", size=9,
                        colorbar=dict(title="健康分")),
            text=df_ok["方法"] + "/" + df_ok["场景"] + "/" + df_ok["文件"],
            hovertemplate="%{text}<br>真实 %{x:.3f} · 预测 %{y:.3f}<extra></extra>"))
        lim = float(np.nanmax([df_ok["真实ATE"].max(), df_ok["预测ATE"].max()])) * 1.1
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines",
                                 line=dict(dash="dash", color="gray"), showlegend=False))
        from scipy.stats import spearmanr
        rho = spearmanr(df_ok["真实ATE"], df_ok["预测ATE"]).statistic if len(df_ok) > 3 else float("nan")
        fig.update_layout(height=430, xaxis_title="真实 ATE (m)", yaxis_title="预测 ATE (m)",
                          title=f"预测 vs 真实 ATE (n={len(df_ok)}, 训练集内) · Spearman ρ = {rho:.3f}",
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("⚠ 上图为模型对训练数据自身的拟合 (仅作一致性检查)。真实泛化水平以上方分组交叉验证指标为准。")
