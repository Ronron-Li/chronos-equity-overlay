"""base18 在与 Chronos 完全相同的台面(694 宇宙 / 2025-2026 / 按天 rank-IC)上的 IC。
base18 训到 2024-12-31, 预测 2025-01-01→2026-07-10 = OOS(和 Chronos 零样本一样是样本外)。
特征公式 = verify_features_equiv.inline_old(已证 == 线上)。"""
import numpy as np, pandas as pd, lightgbm as lgb
import os
from pathlib import Path
D = Path(os.environ.get("DATA_DIR", "./data"))
close = pd.read_parquet(D/"combined_close.parquet")
volume = pd.read_parquet(D/"combined_volume.parquet")

BASE18 = ["ma_dev60","ma_dev20","ret20","ret60","ret5","ret1","rsi","macd_hist","bb_pctb",
          "volatility","vol_ratio","vol_rank","mkt_breadth","mkt_dispersion",
          "mkt_momentum_20d","vix_proxy","extreme_move_pct","stock_vs_mkt_5d"]

def compute(close, volume):
    f={}; ret1=close.pct_change(1); ret5=close.pct_change(5)
    ret20=close.pct_change(20); ret60=close.pct_change(60)
    ma20=close.rolling(20).mean(); ma60=close.rolling(60).mean()
    f["ma_dev20"]=(close-ma20)/ma20; f["ma_dev60"]=(close-ma60)/ma60
    f["ret1"]=ret1; f["ret5"]=ret5; f["ret20"]=ret20; f["ret60"]=ret60
    delta=close.diff(); gain=delta.clip(lower=0).rolling(14).mean()
    lossr=(-delta.clip(upper=0)).rolling(14).mean()
    rs=gain/lossr.replace(0,np.nan); f["rsi"]=100-(100/(1+rs))
    ema12=close.ewm(span=12,adjust=False).mean(); ema26=close.ewm(span=26,adjust=False).mean()
    f["macd_hist"]=(ema12-ema26)-(ema12-ema26).ewm(span=9,adjust=False).mean()
    bmid=close.rolling(20).mean(); bstd=close.rolling(20).std()
    f["bb_pctb"]=(close-(bmid-2*bstd))/(4*bstd).replace(0,np.nan)
    f["volatility"]=ret1.rolling(20).std()
    vma=volume.rolling(20).mean(); f["vol_ratio"]=volume/vma.replace(0,np.nan)
    f["vol_rank"]=volume.rank(axis=1,pct=True)
    mb=(ret1>0).sum(1)/ret1.notna().sum(1); md=ret1.std(1); mr=ret1.mean(1)
    mm=(1+mr).rolling(20).apply(np.prod,raw=True)-1
    vp=mr.rolling(5).std()/mr.rolling(60).std().replace(0,np.nan)
    em=(ret1.abs()>0.05).sum(1)/ret1.notna().sum(1); bc=close.columns
    for n,s in [("mkt_breadth",mb),("mkt_dispersion",md),("mkt_momentum_20d",mm),
                ("vix_proxy",vp),("extreme_move_pct",em)]:
        f[n]=pd.DataFrame(np.repeat(s.values[:,None],len(bc),1),index=close.index,columns=bc)
    mkt5=(1+mr).rolling(5).apply(lambda x:(1+x).prod()-1,raw=True)
    f["stock_vs_mkt_5d"]=ret5.sub(mkt5,axis=0)
    return f

feats=compute(close,volume)
target=close.shift(-1)/close-1
X=pd.concat([feats[n].stack().rename(n) for n in BASE18],axis=1)
X["target"]=target.stack().reindex(X.index)
X=X.reset_index(); X.columns=["date","ticker"]+BASE18+["target"]
X=X.dropna(subset=BASE18+["target"])

tr=X[X["date"]<="2024-12-31"]; te=X[X["date"]>="2025-01-01"].copy()
params=dict(objective="regression",learning_rate=0.05,num_leaves=63,min_child_samples=100,
            subsample=0.8,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=0.1,verbose=-1,num_threads=4)
m=lgb.train(params,lgb.Dataset(tr[BASE18].values,label=tr["target"].values),500)
te["pred"]=m.predict(te[BASE18].values)
print(f"train rows={len(tr):,}  test rows={len(te):,}  ({te['date'].min().date()}→{te['date'].max().date()})")

# 按天 rank-IC, 对未来 1日 和 5日(Chronos 原生), 分年
from scipy.stats import spearmanr
pred_wide=te.pivot(index="date",columns="ticker",values="pred")
for h in (1,5):
    fwd=close.pct_change(h,fill_method=None).shift(-h)
    ics=[];dts=[]
    for d in pred_wide.index:
        if d not in fwd.index: continue
        a=pred_wide.loc[d]; b=fwd.loc[d]; mk=a.notna()&b.notna()
        if mk.sum()>100: ics.append(spearmanr(a[mk],b[mk]).correlation); dts.append(d)
    ics=pd.Series(ics,index=pd.to_datetime(dts))
    print(f"\nbase18 vs 未来{h}日  (694宇宙, OOS 2025-2026):")
    print(f"  全窗: IC {ics.mean():+.4f}  t {ics.mean()/ics.std()*np.sqrt(len(ics)):+.2f}  正天数 {(ics>0).mean()*100:.0f}%  N={len(ics)}")
    for y,g in ics.groupby(ics.index.year):
        print(f"    {y}: IC {g.mean():+.4f}  t {g.mean()/g.std()*np.sqrt(len(g)):+.2f}  N={len(g)}")
