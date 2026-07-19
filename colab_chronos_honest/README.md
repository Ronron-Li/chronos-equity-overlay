# colab_chronos_honest — Chronos 在无幸存者面板上的诚实验证

回答两个问题(承接 `colab_chronos/`,但把宇宙从 694 SimFin 换成 Polygon 无幸存者):

1. **诚实 IC**：Chronos 零样本预测放到点时 top-700(含退市票)上,rank-IC 还剩多少?
2. **可交易裁决**：`final = z(lgbm) + γ·z(chronos)`,15bp 成本 / 10 日调仓 / TOP10,叠加能不能跑赢 base18 基线?

## 为什么要这一版

`colab_chronos/` 的 Chronos 裸 IC 是 **+0.027(t 3.2)**,但那是在**有幸存者偏差的 694 SimFin 宇宙**上;而 base18 的 IC≈0 是在 **Polygon 无幸存者面板**上——两者诚实度不对等。本包让 Chronos 和 base18 站到**同一个无幸存者宇宙**上,才是干净对比。

## 口径纪律(和主线一致)

- checkpoint 钉死 `amazon/chronos-bolt-base`(2024-11),预测**只在 2025-01-02 之后**(躲预训练泄漏)
- 零样本不微调;每个预测输入 = 当日及以前 252 日 log return
- 宇宙 = 每日点时 trailing-60d-ADV top-700(= `retrain_eval.py`),含退市票
- base18 训到 2024-12-31、预测 2025-2026 = 样本外(和 Chronos 零样本对等)
- 引擎 = `common/evaluate.simple_backtest` 逐字内联(TOP10/10日调仓/EXIT_RANK=20/15bp)
- 特征 = `common/features.build_features` 逐字内联(18 特征;mkt_* 基准篮子 = 1712 流动性并集)

## 用法

### 1. 本地建数据包(已生成)
```bash
/opt/anaconda3/bin/python3 build_honest_panel.py
```
产出 `pack/`:`close.parquet`(18.6MB)、`volume.parquet`(25.1MB)、`univ_mask.parquet`(0.9MB)、`meta.json`。
源数据 = `../us market data/derived/panels/{adj_close,adj_volume,dollar_volume}.parquet`(Polygon 12159 只,2016-05→2026-06)。

### 2. Colab 跑 notebook
1. 打开 `chronos_honest.ipynb`,Runtime → 改成 **GPU(T4)**
2. 跑第 0 段时上传 `pack/` 里那三个 parquet(可多选)
3. 从上到下跑。**推理约 40–70 分钟**(T4,~380 天 × ~700 票)
4. notebook 直接打印:诚实裸 IC(问题①)+ base18 同台面 IC + 叠加回测(问题②)
5. 末尾下载 `chronos_features_honest.parquet` 存档

### 3. 读结果
- **问题①**:看 "诚实裸 IC" 段,Chronos 的 fm_pred5/pred10 vs 未来 1/5/10 日 IC 与逐年 t 值。和 694 上的 +0.027 对比——**掉多少 = 幸存者偏差贡献了多少**。
- **问题②**:看叠加回测段。裁决 = `F0.25/F0.5/F1.0`(叠加)是否在总收益/Sharpe 上稳定压过 `A 基线`。裸 IC 正 ≠ 叠加赚钱;这段才是"值不值得上"的真答案。

## 已知的诚实基准(本地已跑,供对照)

| | 694 SimFin(有偏) | 1712 Polygon(无偏) |
|---|---|---|
| base18 vs 1日 IC (2025-26 OOS) | −0.013 | −0.012 |
| base18 vs 5日 IC (2025-26 OOS) | −0.000 | **−0.020 (t−2.3)** |
| Chronos vs 5日 IC | **+0.027 (t3.2)** | ← 本包待测 |

base18 两个宇宙上都是零到负;Chronos 无偏宇宙上的数字是这个包要填的空。

## 文件
- `build_honest_panel.py` — 本地切数据包
- `gen_notebook.py` — 生成 notebook(改逻辑改这个,别直接改 ipynb)
- `chronos_honest.ipynb` — Colab notebook(自包含,只依赖 pack/ 三件)
- `pack/` — 上传给 Colab 的数据
