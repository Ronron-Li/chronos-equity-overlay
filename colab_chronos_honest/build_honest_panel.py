"""本地运行:从 Polygon 无幸存者大面板切出 Colab 可上传的诚实面板包。

产出 pack/ :
  close.parquet   date×symbol  拆分调整收盘(含退市票, survivorship-free)
  volume.parquet  date×symbol  成交量(LGBM 特征用)
  univ_mask.parquet date×symbol  bool, 点时 trailing-60d-ADV top-700(= retrain_eval 口径)
  meta.json

宇宙 = 每日点时 top-700,面板列 = 2020-07 起曾进过 top-700 的并集(1712 只)。
mkt_* 特征在 Colab 端就用这个流动性并集当基准篮子(= common.features 的设计意图)。
"""
import json
import os
from pathlib import Path
import pandas as pd

SRC = Path(os.environ.get("PANELS_DIR", "./data/panels"))
OUT = Path(os.environ.get("OUT_DIR", "./pack"))
OUT.mkdir(parents=True, exist_ok=True)

UNIVERSE_N, ADV_LOOKBACK = 700, 60

close = pd.read_parquet(SRC / "adj_close.parquet")
volume = pd.read_parquet(SRC / "adj_volume.parquet")
dv = pd.read_parquet(SRC / "dollar_volume.parquet")

adv = dv.rolling(ADV_LOOKBACK, min_periods=20).mean()
mask_full = adv.rank(axis=1, ascending=False) <= UNIVERSE_N
mask_full = mask_full.loc["2020-07-01":]          # 预测/训练关心的区段
ever = mask_full.any(axis=0)
uni = sorted(ever[ever].index.tolist())

close_t = close[uni]                               # 保留完整历史(含 2016 起, 供上下文/warmup)
volume_t = volume[uni]
mask_t = mask_full.reindex(columns=uni).fillna(False)

close_t.to_parquet(OUT / "close.parquet")
volume_t.to_parquet(OUT / "volume.parquet")
mask_t.to_parquet(OUT / "univ_mask.parquet")

meta = dict(
    universe_n=UNIVERSE_N, adv_lookback=ADV_LOOKBACK,
    n_symbols=len(uni), n_days=int(close_t.shape[0]),
    date_start=str(close_t.index.min().date()), date_end=str(close_t.index.max().date()),
    mask_from="2020-07-01",
    note="survivorship-free (delisted retained); split-adj no-div (== SimFin 口径); "
         "univ_mask = daily PIT trailing-60d-ADV top-700",
)
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
for f in ["close.parquet", "volume.parquet", "univ_mask.parquet"]:
    print(f"  {f}: {(OUT/f).stat().st_size/1e6:.1f} MB")
