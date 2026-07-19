"""
evaluate_chronos.py — Chronos-Bolt 零样本预测的裸 IC + 叠加回测。

  裸 IC:  fm_pred5 对已实现未来 1/5/10 日收益的日度 Rank IC(它自己有没有预测力)
  叠加:   final = z(lgbm) + γ×z(fm_pred5), γ∈{0.25, 0.5}
          折:2025 全年、2026H1(均在 checkpoint 发布后,无预训练泄漏)
          引擎/宇宙与 sector 系列实验完全同口径
"""
import sys, json, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments" / "holdout_validation"))
sys.path.insert(0, str(Path(__file__).parent.parent / "colab_retrain"))

import numpy as np
import pandas as pd
import lightgbm as lgb

from common.data import load_combined
from common.features import build_features, universe_asof, FEATURE_NAMES
from common.evaluate import simple_backtest, ic_report, fmt

DATA_DIR = str(Path(__file__).parent.parent / "colab_retrain" / "data")
FM = Path(__file__).parent / "chronos_features.parquet"

LGB = {"objective": "regression", "metric": "mae", "learning_rate": 0.05,
       "num_leaves": 63, "min_child_samples": 100, "subsample": 0.8,
       "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 0.1,
       "verbose": -1, "n_jobs": -1}
FOLDS = [("2025-01-01", "2026-01-01"), ("2026-01-01", "2026-07-11")]
TRAIN_START = "2020-07-01"
GAMMAS = [0.25, 0.5]

close, high, low, volume = load_combined(DATA_DIR)
frames = build_features(close, volume)
label = close.pct_change(1, fill_method=None).shift(-1)

fm = pd.read_parquet(FM)
fm_pred5 = fm.pivot(index="date", columns="symbol", values="fm_pred5") \
             .reindex(columns=close.columns)

def zscore(df):
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)

# ── 1. 裸 IC ──────────────────────────────────────────────────────────────
print("===== Chronos 裸预测力(日度 Rank IC)=====")
for h in (1, 5, 10):
    fwd = close.pct_change(h, fill_method=None).shift(-h)
    ics = []
    for d in fm_pred5.index:
        if d not in fwd.index:
            continue
        a, b = fm_pred5.loc[d], fwd.loc[d]
        m = a.notna() & b.notna()
        if m.sum() > 100:
            ics.append(a[m].rank().corr(b[m].rank()))
    ics = pd.Series(ics)
    print(f"  vs 未来{h:>2}日: IC {ics.mean():+.4f}  IR {ics.mean()/ics.std():+.2f}  "
          f"正天数 {(ics>0).mean()*100:.0f}%  N={len(ics)}")

# 裸 Chronos top10 组合(它自己单干的话)
uni_now = universe_asof(close, volume, "2025-01-01")
sc_naked = zscore(fm_pred5[uni_now]).shift(1)
bt_naked = simple_backtest(sc_naked, close[uni_now], "2025-01-02", "2026-07-10")
print(fmt("\n裸 Chronos top10 组合", bt_naked))

# ── 2. 叠加回测 ───────────────────────────────────────────────────────────
def stack(start, end):
    idx = close.index
    mask = (idx >= start) & (idx < end)
    cut = idx.searchsorted(pd.Timestamp(end)) - 2
    if cut > 0:
        mask &= idx <= idx[cut]
    dates = idx[mask]
    X = pd.concat([frames[f].loc[dates].stack() for f in FEATURE_NAMES], axis=1)
    X.columns = FEATURE_NAMES
    y = label.loc[dates].stack()
    df = X.join(y.rename("l"), how="inner").replace([np.inf, -np.inf], np.nan).dropna()
    return df[FEATURE_NAMES], df["l"]

for tr_end, va_end in FOLDS:
    t0 = time.time()
    X, y = stack(TRAIN_START, tr_end)
    mdl = lgb.train(LGB, lgb.Dataset(X, label=y), 500)
    uni = universe_asof(close, volume, tr_end)
    idx = close.index
    dts = idx[(idx >= tr_end) & (idx < va_end)]
    Xv = pd.concat([frames[f].loc[dts, uni].stack() for f in FEATURE_NAMES], axis=1)
    Xv.columns = FEATURE_NAMES
    Xv = Xv.replace([np.inf, -np.inf], np.nan).dropna()
    pr = pd.Series(mdl.predict(Xv.values), index=Xv.index).unstack(level=1) \
           .reindex(index=dts, columns=uni)
    zL = zscore(pr)
    zF = zscore(fm_pred5.loc[dts, [c for c in uni if c in fm_pred5.columns]]) \
           .reindex(columns=uni)

    print(f"\n===== fold {tr_end} → {va_end}  ({time.time()-t0:.0f}s) =====")
    bt = simple_backtest(zL.shift(1), close[uni], tr_end, va_end)
    print(fmt("A  基线 z(lgbm)", bt))
    for g in GAMMAS:
        sc = (zL + g * zF.fillna(0)).shift(1)
        bt = simple_backtest(sc, close[uni], tr_end, va_end)
        print(fmt(f"F{g}: + {g}×z(chronos)", bt))
