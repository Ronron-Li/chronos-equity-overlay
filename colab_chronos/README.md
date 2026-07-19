# colab_chronos — 时序基础模型("世界模型")叠加实验

假设:Chronos-Bolt(Amazon 2024-11,预训练于海量通用时间序列)对个股未来 5-10 日
收益的零样本预测,叠加到 LGBM 分数上有增量。

结构(与主观信号 tilt 同款,分数层叠加,不训练):
    final = z(lgbm) + γ × z(fm_pred5)        γ ∈ {0.25, 0.5}

## Leak 协议(本实验的命门)

预训练泄漏:模型 2024-11 发布,预训练语料可能含 ≤2024 的市场数据 ——
它对 2024 以前的"预测"可能是背书。因此:
  1. checkpoint 钉死 amazon/chronos-bolt-base,不换新版(新版数据截止更晚,干净窗口更短)
  2. 预测与回测都只在 2025-01-02 之后
  3. 零样本,不微调(避免自己引入标签泄漏)
  4. FM 特征不进 LGBM 训练(历史段特征被记忆效应污染),只做分数叠加
  5. 每个预测输入 = 当日及以前 252 日收益

## 流程

1. Colab(GPU T4)上传 chronos_inference.ipynb + close_panel.parquet,跑完下载
   chronos_features.parquet(~25 万行)
2. 放回本目录,告诉 Claude → 本地跑 evaluate_chronos.py:
   裸 IC(FM 自己有没有选股能力)+ γ 叠加 vs 基线(2025/2026H1 两折,简化引擎)
3. 赢 → RM 引擎确认;输 → 第 6 个被证伪的变体,归档
