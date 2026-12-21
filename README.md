# VIO 运行日志巡检与周报生成 — 复现说明

选题 12：VIO 轨迹 = 定位系统运行日志 → 模型发现异常 → 自动生成巡检报告（周报）。
本包为**可一键复现的完整代码包**：附带全部训练好的模型与示例数据，无需现场训练即可跑通全流程。

## 1. 环境要求

- Python 3.10+（开发环境：Python 3.12 + CUDA GPU，CPU 亦可运行，仅训练稍慢）
- 依赖安装：

```bash
pip install -r requirements.txt

# 以下两项为可选（仅训练神经网络 / 绘图需要）:
pip install torch matplotlib        # torch 按 pytorch.org 官网命令装对应 CUDA 版
```

## 2. 目录结构

```
UAV_Log_Inspection/
├── requirements.txt          # 依赖清单
├── test_script.py            # 一键冒烟测试（全流程 ~10 秒）
├── data/                     # 训练/巡检数据（136 条带标签日志）
│   └── <方法>/<场景>/<ATE>.txt     # 命名约定: 文件名即该轨迹的 ATE RMSE(米), 弱标签
├── test/                     # 独立测试集（EuRoC 32 条, 从未参与任何训练）
│   └── <场景>/<ATE>.txt            # MH1~MH5 / V11 / V12
└── src/
    ├── app.py                # Streamlit Web 界面入口
    ├── analyzer/             # 飞控日志(.bin/.ulg)看板（Web 界面的另一个页签）
    └── vio_diagnosis/        # ★ 本项目核心
        ├── traj_io.py        #   轨迹读取(TUM 格式) / 数据集扫描 / 四元数约定自动检测
        ├── features.py       #   29 维五类无真值健康指标
        ├── health_model.py   #   GBDT 整体评级模型（评级/区间/归因）
        ├── anomaly_model.py  #   IsolationForest 逐帧异常检测（浅层基线）
        ├── neural_anomaly.py #   ★ Transformer-AE / LSTM-AE 序列自编码器（主力）
        ├── localize.py       #   规则退化定位（突变时段 + 物理原因）
        ├── report.py         #   巡检周报生成器
        ├── train.py          #   GBDT 训练 CLI（含防泄漏评估）
        ├── train_neural.py   #   神经网络训练 CLI（--arch lstm|transformer）
        ├── train_anomaly.py  #   IForest 训练 CLI
        ├── plot_neural_results.py       # 训练曲线 + LOSO 评估图（带标注）
        ├── plot_neural_results_clean.py # 同数据无文字版（PPT 用）
        ├── evaluate.py / ablation_gru.py / capacity_scan.py  # 评估与消融
        └── models/           #   ★ 附带全部训练好的模型
            ├── anomaly_transformer_ae.pkl   # Transformer-AE（主力, α=0.25）
            ├── anomaly_lstm_ae.pkl          # LSTM-AE（对照）
            ├── anomaly_iforest.pkl          # IsolationForest（浅层基线）
            └── vio_health_gbdt.pkl          # GBDT 评级模型
```

## 3. 一键复现命令

```bash
# 0) 冒烟测试（全流程 ~10 秒）
python test_script.py
# 注意: 最后打印 "错误: 找不到文件 data/log100.bin" 是仓库原有行为, 非故障;
# 关键看 "VIO 测试通过!" 输出。

# 1) 单文件诊断 CLI（健康分 + 退化时段 + 双模型异常率）
python src/vio_diagnosis/__main__.py data/change6.6_ours/city_day_high/0.089334.txt

# 2) 批量巡检 + 生成 Markdown 周报（~1 分钟）
python src/vio_diagnosis/report.py --data data --out results/巡检报告.md

# 3) 独立测试集评估（EuRoC 32 条误报检查）
python src/vio_diagnosis/train.py --test-dir test

# 4) 重训模型（可选, 仓库已附带等价模型）
python src/vio_diagnosis/train_neural.py --arch transformer   # Transformer-AE（需 torch）
python src/vio_diagnosis/train.py                             # GBDT

# 5) 训练/评估图（训练曲线 + LOSO ROC/散点/分布, 需 torch+matplotlib）
python src/vio_diagnosis/plot_neural_results.py               # 带标注版 (~20 分钟, 含 12 折交叉验证)
python src/vio_diagnosis/plot_neural_results_clean.py         # 无文字版 PPT 用 (~4 分钟)

# 6) Web 界面
streamlit run src/app.py --server.port 8765 --server.headless true
# 浏览器打开 http://localhost:8765 → 侧栏选「🩺 VIO 日志巡检与报告」
```

## 4. 预期关键指标（对照验证）

| 指标 | 预期值 |
|---|---|
| Transformer-AE LOSO AUC（退化 vs 健康, 12 折） | **0.975** |
| Transformer-AE Spearman ρ / 健康误报率 | 0.757 / 3.4% |
| EuRoC 独立测试集（32 条） | 异常率均值 0.58%, 超 5% 告警 **0 条** |
| LSTM-AE / IForest 对照 AUC | 0.863 / 0.855 |
| GBDT LOSO MAE / 独立测试集 MAE | 0.054 m / 0.043 m（分级±1 一致率 100%） |

评估协议：Leave-One-Scene-Out 12 折（整场景留一防泄漏）；标签规则：退化 ATE≥0.30 m，健康 ATE≤0.15 m。
`plot_neural_results.py` 生成图中的数字即由该协议实测得出，可与上表逐位对照。

## 5. 数据格式

轨迹文件为 TUM 格式文本：`时间戳(s) tx ty tz qx qy qz qw`，每行一帧。
四元数 wxyz/qxyz 两种顺序自动检测，无需手工配置。
自有数据只需按 `data/<方法>/<场景>/<ATE>.txt` 命名放入即可被扫描（ATE 仅用于评估，
模型推理完全不需要真值）。
