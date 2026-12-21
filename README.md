# UAV_Log_Inspection

VIO 运行日志巡检与周报自动生成（课程大作业 · 选题 12）。

以 VIO 轨迹为"定位系统运行日志"：Transformer-AE（主力）+ LSTM-AE + IsolationForest 三模型对照做逐帧异常检测，GBDT 做整体健康评级，规则引擎定位突变时段，最终自动生成 Markdown 巡检周报。

- **复现方式**：全部命令、目录结构、预期指标见 [`复现说明.md`](复现说明.md)
- 本包附带全部训练好的模型与示例数据（136 条训练巡检 + 32 条 EuRoC 独立测试），无需现场训练即可跑通
- 关键指标：Transformer-AE LOSO AUC **0.975**（健康误报 3.4%）；EuRoC 测试集零告警误报；GBDT 测试集 MAE 0.043 m
