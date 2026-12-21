# UAV_Log_Inspection

VIO 运行日志巡检与周报自动生成（课程大作业 · 选题 12）。

以 VIO 轨迹为"定位系统运行日志"：Transformer-AE（主力）+ LSTM-AE + IsolationForest 三模型对照做逐帧异常检测，GBDT 做整体健康评级，规则引擎定位突变时段，最终自动生成 Markdown 巡检周报。

关键指标：Transformer-AE LOSO AUC **0.975**（健康误报 3.4%）· EuRoC 独立测试集零告警误报 · GBDT 测试集 MAE 0.043 m（分级±1 一致率 100%）

## 1. 环境要求

- Python 3.10+（开发环境：Python 3.12 + CUDA GPU；CPU 亦可运行，仅训练稍慢）

```bash
pip install -r requirements.txt

# 可选（仅重训神经网络 / 生成评估图需要）:
pip install torch matplotlib    # torch 按 pytorch.org 官网命令装对应 CUDA 版
```

## 2. 目录结构

```
UAV_Log_Inspection/
├── requirements.txt          # 依赖清单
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
        ├── plot_neural_results.py        # 训练曲线 + LOSO 评估图（带标注）
        ├── plot_neural_results_clean.py  # 同数据无文字版（PPT 用）
        └── models/           #   ★ 附带全部训练好的模型（无需现场训练）
            ├── anomaly_transformer_ae.pkl   # Transformer-AE（主力, α=0.25）
            ├── anomaly_lstm_ae.pkl          # LSTM-AE（对照）
            ├── anomaly_iforest.pkl          # IsolationForest（浅层基线）
            └── vio_health_gbdt.pkl          # GBDT 评级模型
```

## 3. 数据准备

仓库不含轨迹数据，运行 CLI / 批量巡检需按以下结构自备（文件名即弱标签）：

```
data/<方法>/<场景>/<ATE>.txt      # 训练/巡检数据, 文件名 = 该轨迹 ATE RMSE(米)
test/<场景>/<ATE>.txt             # 独立测试集 (EuRoC MH1~MH5 / V11 / V12)
```

轨迹文件为 TUM 格式文本：`时间戳(s) tx ty tz qx qy qz qw`，每行一帧；
四元数 wxyz/qxyz 两种顺序自动检测。ATE 仅用于评估，模型推理完全不需要真值。
放入自有数据只需遵守命名约定，无需其他配置。

## 4. 复现命令

```bash
# 1) 单文件诊断 CLI（健康分 + 退化时段 + 双模型异常率）
python src/vio_diagnosis/__main__.py data/<方法>/<场景>/<ATE>.txt

# 2) 批量巡检 + 生成 Markdown 周报（~1 分钟）
python src/vio_diagnosis/report.py --data data --out results/巡检报告.md

# 3) 独立测试集评估（误报检查）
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

## 5. 预期关键指标（对照验证）

| 指标 | 预期值 |
|---|---|
| Transformer-AE LOSO AUC（退化 vs 健康, 12 折） | **0.975** |
| Transformer-AE Spearman ρ / 健康误报率 | 0.757 / 3.4% |
| EuRoC 独立测试集（32 条） | 异常率均值 0.58%, 超 5% 告警 **0 条** |
| LSTM-AE / IForest 对照 AUC | 0.863 / 0.855 |
| GBDT LOSO MAE / 独立测试集 MAE | 0.054 m / 0.043 m（分级±1 一致率 100%） |

评估协议：Leave-One-Scene-Out 12 折（整场景留一防泄漏）；标签规则：退化 ATE≥0.30 m，健康 ATE≤0.15 m。
`plot_neural_results.py` 生成图中的数字即由该协议实测得出，可与上表逐位对照。
