"""生成 chronos_honest.ipynb —— 自包含 Colab notebook。
只依赖 pack/ 里的 close.parquet / volume.parquet / univ_mask.parquet。
内联了 build_features(base18) 与 simple_backtest,和项目 common/ 逐字同口径。"""
import json
from pathlib import Path

OUT = Path(__file__).parent / "chronos_honest.ipynb"


def md(*s):
    return {"cell_type": "markdown", "metadata": {}, "source": list(s)}


def code(*s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": list(s)}


cells = []

cells.append(md(
    "# Chronos 诚实验证 —— 无幸存者面板上的 IC + 叠加回测\n",
    "\n",
    "两个问题一次回答:\n",
    "1. **诚实 IC**：把 Chronos 零样本预测放到 Polygon 无幸存者宇宙(点时 top-700,含退市票)上,rank-IC 还剩多少?\n",
    "2. **可交易裁决**：`final = z(lgbm) + γ·z(chronos)`,15bp 成本、10 日调仓,叠加后能不能跑赢 base18 基线?\n",
    "\n",
    "**Leak 红线(照搬原实验)**:checkpoint 钉死 `amazon/chronos-bolt-base`(2024-11),预测只在 **2025-01-02 之后**,零样本不微调,每个预测输入=当日及以前 252 日 log return。\n",
    "\n",
    "**用法**:Runtime→GPU(T4)。上传 `pack/` 里的三个文件(`close.parquet` `volume.parquet` `univ_mask.parquet`),从上到下跑。推理约 40–70 分钟(T4)。\n"))

cells.append(md("## 0. 环境 + 上传数据"))
cells.append(code(
    "!pip -q install chronos-forecasting pyarrow lightgbm scipy\n",
    "import torch, time, numpy as np, pandas as pd\n",
    "from scipy.stats import spearmanr\n",
    "print('cuda:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')\n"))
cells.append(code(
    "# 上传 close.parquet / volume.parquet / univ_mask.parquet(可多选)\n",
    "import os\n",
    "need = ['close.parquet','volume.parquet','univ_mask.parquet']\n",
    "if not all(os.path.exists(f) for f in need):\n",
    "    from google.colab import files; files.upload()\n",
    "close = pd.read_parquet('close.parquet')\n",
    "volume = pd.read_parquet('volume.parquet')\n",
    "mask  = pd.read_parquet('univ_mask.parquet').reindex(index=close.index, columns=close.columns).fillna(False)\n",
    "print('close', close.shape, close.index.min().date(),'->',close.index.max().date())\n",
    "print('daily PIT universe median', int(mask.sum(1).median()))\n"))

cells.append(md("## 1. Chronos-Bolt 推理(GPU)——只预测每日点时宇宙内的票"))
cells.append(code(
    "MODEL_ID = 'amazon/chronos-bolt-base'   # 钉死 2024-11 checkpoint\n",
    "from chronos import BaseChronosPipeline\n",
    "pipe = BaseChronosPipeline.from_pretrained(MODEL_ID, device_map='cuda', torch_dtype=torch.bfloat16)\n",
    "print('loaded', MODEL_ID)\n"))
cells.append(code(
    "ret = close.pct_change(fill_method=None); logret = np.log1p(ret)\n",
    "CTX, HORIZON, START, BATCH = 252, 10, '2025-01-02', 256\n",
    "dates = close.index[close.index >= START]\n",
    "print(f'预测日 {len(dates)}  (leak 红线 {START})')\n",
    "rows = []; t0 = time.time()\n",
    "for di, d in enumerate(dates):\n",
    "    pos = logret.index.get_loc(d)\n",
    "    if pos < CTX: continue\n",
    "    win = logret.iloc[pos-CTX+1:pos+1]                 # 含当日, 无未来\n",
    "    day_uni = mask.loc[d]; day_uni = list(day_uni[day_uni].index)   # 当日点时宇宙\n",
    "    valid = [s for s in day_uni if win[s].notna().sum() >= CTX*0.9]\n",
    "    if not valid: continue\n",
    "    ctxs = [torch.tensor(win[s].fillna(0.0).values, dtype=torch.float32) for s in valid]\n",
    "    qs_all = []\n",
    "    for i in range(0, len(ctxs), BATCH):\n",
    "        q, _ = pipe.predict_quantiles(context=ctxs[i:i+BATCH], prediction_length=HORIZON,\n",
    "                                      quantile_levels=[0.1, 0.5, 0.9])\n",
    "        qs_all.append(q.float().cpu().numpy())\n",
    "    qs = np.concatenate(qs_all); med = qs[:, :, 1]\n",
    "    pred5  = med[:, :5].sum(1); pred10 = med[:, :10].sum(1)\n",
    "    unc5   = (qs[:, :5, 2] - qs[:, :5, 0]).sum(1)\n",
    "    for s, p5, p10, u5 in zip(valid, pred5, pred10, unc5):\n",
    "        rows.append((d, s, p5, p10, u5))\n",
    "    if di % 20 == 0:\n",
    "        el = time.time()-t0\n",
    "        print(f'{di+1}/{len(dates)} days, {len(rows):,} rows, {el/60:.1f}min, '\n",
    "              f'ETA {el/(di+1)*(len(dates)-di-1)/60:.0f}min', flush=True)\n",
    "fm = pd.DataFrame(rows, columns=['date','symbol','fm_pred5','fm_pred10','fm_unc5'])\n",
    "fm.to_parquet('chronos_features_honest.parquet')\n",
    "print('saved', fm.shape)\n"))

cells.append(md("## 2. 诚实裸 IC(问题①)—— Chronos 在无幸存者宇宙上的选股力"))
cells.append(code(
    "P5  = fm.pivot(index='date', columns='symbol', values='fm_pred5').reindex(columns=close.columns)\n",
    "P10 = fm.pivot(index='date', columns='symbol', values='fm_pred10').reindex(columns=close.columns)\n",
    "def rankic(P, native_h, label):\n",
    "    print(f'===== {label}(原生 {native_h} 日)=====')\n",
    "    for h in (1, 5, 10):\n",
    "        fwd = close.pct_change(h, fill_method=None).shift(-h)\n",
    "        ics=[]; dts=[]\n",
    "        for d in P.index:\n",
    "            if d not in fwd.index: continue\n",
    "            a, b = P.loc[d], fwd.loc[d]; m = a.notna() & b.notna()\n",
    "            if m.sum() > 100: ics.append(spearmanr(a[m], b[m]).correlation); dts.append(d)\n",
    "        ic = pd.Series(ics, index=pd.to_datetime(dts))\n",
    "        tag = '  <- 原生口径' if h==native_h else ''\n",
    "        print(f'  vs 未来{h:>2}日: IC {ic.mean():+.4f}  t {ic.mean()/ic.std()*np.sqrt(len(ic)):+.2f}  '\n",
    "              f'正天数 {(ic>0).mean()*100:.0f}%  N={len(ic)}{tag}')\n",
    "        if h==native_h:\n",
    "            for y,g in ic.groupby(ic.index.year):\n",
    "                print(f'        {y}: IC {g.mean():+.4f}  t {g.mean()/g.std()*np.sqrt(len(g)):+.2f}  N={len(g)}')\n",
    "rankic(P5, 5, 'fm_pred5'); rankic(P10, 10, 'fm_pred10')\n"))

cells.append(md("## 3. base18 同台面 head-to-head + LGBM 分数(供叠加)\n",
                "内联的 `build_features` 与项目 `common/features.py` 逐字同口径(18 特征、mkt_* 用流动性并集当基准篮子)。"))
cells.append(code(
    "FEATURE_NAMES = ['ma_dev60','ma_dev20','ret20','ret60','ret5','ret1','rsi','macd_hist',\n",
    "  'bb_pctb','volatility','vol_ratio','vol_rank','mkt_breadth','mkt_dispersion',\n",
    "  'mkt_momentum_20d','vix_proxy','extreme_move_pct','stock_vs_mkt_5d']\n",
    "def build_features(close, volume):\n",
    "    ret1=close.pct_change(1,fill_method=None); ret5=close.pct_change(5,fill_method=None)\n",
    "    ret20=close.pct_change(20,fill_method=None); ret60=close.pct_change(60,fill_method=None)\n",
    "    ma20=close.rolling(20).mean(); ma60=close.rolling(60).mean()\n",
    "    delta=close.diff(); gain=delta.clip(lower=0).rolling(14).mean(); loss=(-delta.clip(upper=0)).rolling(14).mean()\n",
    "    rs=gain/loss.replace(0,np.nan); rsi=100-(100/(1+rs))\n",
    "    ema12=close.ewm(span=12,adjust=False).mean(); ema26=close.ewm(span=26,adjust=False).mean()\n",
    "    macd=(ema12-ema26)-(ema12-ema26).ewm(span=9,adjust=False).mean()\n",
    "    bmid=close.rolling(20).mean(); bstd=close.rolling(20).std()\n",
    "    bbp=(close-(bmid-2*bstd))/(4*bstd).replace(0,np.nan)\n",
    "    vol=ret1.rolling(20).std(); vma=volume.rolling(20).mean()\n",
    "    vratio=volume/vma.replace(0,np.nan); vrank=volume.rank(axis=1,pct=True)\n",
    "    br=ret1  # 基准篮子 = 全流动性并集\n",
    "    mb=(br>0).sum(1)/br.notna().sum(1); md_=br.std(1); mr=br.mean(1)\n",
    "    mm=(1+mr).rolling(20).apply(np.prod,raw=True)-1\n",
    "    vp=mr.rolling(5).std()/mr.rolling(60).std().replace(0,np.nan)\n",
    "    em=(br.abs()>0.05).sum(1)/br.notna().sum(1)\n",
    "    def bc(s): return pd.DataFrame(np.tile(s.values[:,None],(1,close.shape[1])),index=s.index,columns=close.columns)\n",
    "    mkt5=(1+mr).rolling(5).apply(lambda x:(1+x).prod()-1,raw=True)\n",
    "    return {'ma_dev60':(close-ma60)/ma60,'ma_dev20':(close-ma20)/ma20,'ret20':ret20,'ret60':ret60,\n",
    "      'ret5':ret5,'ret1':ret1,'rsi':rsi,'macd_hist':macd,'bb_pctb':bbp,'volatility':vol,\n",
    "      'vol_ratio':vratio,'vol_rank':vrank,'mkt_breadth':bc(mb),'mkt_dispersion':bc(md_),\n",
    "      'mkt_momentum_20d':bc(mm),'vix_proxy':bc(vp),'extreme_move_pct':bc(em),\n",
    "      'stock_vs_mkt_5d':ret5.sub(mkt5,axis=0)}\n"))
cells.append(code(
    "import lightgbm as lgb\n",
    "frames = build_features(close, volume)\n",
    "label = close.pct_change(1, fill_method=None).shift(-1)\n",
    "# 只用点时宇宙内的行(= retrain_eval build_dataset)\n",
    "def stack(dates):\n",
    "    X = pd.concat([frames[f].loc[dates].stack() for f in FEATURE_NAMES], axis=1); X.columns=FEATURE_NAMES\n",
    "    y = label.loc[dates].stack(); mk = mask.loc[dates].stack()\n",
    "    df = X.join(y.rename('y')).join(mk.rename('u'))\n",
    "    df = df[df['u']].replace([np.inf,-np.inf],np.nan).dropna(subset=FEATURE_NAMES+['y'])\n",
    "    df.index = df.index.set_names(['date','symbol'])\n",
    "    return df\n",
    "tr_dates = close.index[(close.index>='2020-07-01')&(close.index<='2024-12-31')]\n",
    "te_dates = close.index[close.index>='2025-01-02']\n",
    "LGB = dict(objective='regression',learning_rate=0.05,num_leaves=63,min_child_samples=100,\n",
    "           subsample=0.8,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=0.1,verbose=-1,num_threads=4)\n",
    "dtr = stack(tr_dates); print('train rows', len(dtr))\n",
    "m = lgb.train(LGB, lgb.Dataset(dtr[FEATURE_NAMES].values, label=dtr['y'].values), 500)\n",
    "dte = stack(te_dates)\n",
    "dte['pred'] = m.predict(dte[FEATURE_NAMES].values)\n",
    "lgbm_pred = dte['pred'].unstack('symbol').reindex(index=te_dates, columns=close.columns)\n",
    "# base18 head-to-head IC\n",
    "print('\\n===== base18 同台面 rank-IC =====')\n",
    "for h in (1,5):\n",
    "    fwd=close.pct_change(h,fill_method=None).shift(-h); ics=[];dts=[]\n",
    "    for d in lgbm_pred.index:\n",
    "        if d not in fwd.index: continue\n",
    "        a=lgbm_pred.loc[d]; b=fwd.loc[d]; mk=a.notna()&b.notna()\n",
    "        if mk.sum()>100: ics.append(spearmanr(a[mk],b[mk]).correlation); dts.append(d)\n",
    "    ic=pd.Series(ics,index=pd.to_datetime(dts))\n",
    "    print(f'  base18 vs 未来{h}日: IC {ic.mean():+.4f}  t {ic.mean()/ic.std()*np.sqrt(len(ic)):+.2f}  N={len(ic)}')\n"))

cells.append(md("## 4. 叠加回测(问题②)—— 15bp 成本 / 10 日调仓 / TOP10\n",
                "内联的 `simple_backtest` 与 `common/evaluate.py` 逐字同口径。裁决:F 系列(叠加)vs A(基线)。"))
cells.append(code(
    "TOP_N, EXIT_RANK, REBAL_DAYS, COST = 10, 20, 10, 0.0015\n",
    "def simple_backtest(scores, close, start, end):\n",
    "    sc = scores.loc[start:end]; cl = close.reindex(sc.index); ret = cl.pct_change(fill_method=None)\n",
    "    dates=sc.index; port=[1.0]; picks=[]; rc=0; daily=[0.0]\n",
    "    for i in range(1,len(dates)):\n",
    "        today,yest=dates[i],dates[i-1]\n",
    "        if rc%REBAL_DAYS==0:\n",
    "            day=sc.loc[yest].dropna().sort_values(ascending=False)\n",
    "            if len(day)>=TOP_N:\n",
    "                ranked=list(day.index); hold=set(ranked[:EXIT_RANK])\n",
    "                keep=[s for s in picks if s in hold]\n",
    "                fillers=[s for s in ranked[:TOP_N] if s not in keep]\n",
    "                new=(keep+fillers)[:TOP_N]\n",
    "                turn=len(set(new)^set(picks))/TOP_N; port[-1]*=(1-turn*COST); picks=new\n",
    "        rc+=1\n",
    "        r=np.nanmean([ret.loc[today,s] for s in picks if s in ret.columns]) if picks else 0.0\n",
    "        r=0.0 if np.isnan(r) else r; port.append(port[-1]*(1+r)); daily.append(r)\n",
    "    eq=pd.Series(port[:len(dates)],index=dates); dr=pd.Series(daily[:len(dates)],index=dates)\n",
    "    total=eq.iloc[-1]/eq.iloc[0]-1; ann=(1+total)**(252/len(eq))-1\n",
    "    sharpe=(dr.mean()*252-0.04)/(dr.std()*np.sqrt(252)) if dr.std()>0 else 0\n",
    "    mdd=(eq/eq.cummax()-1).min()\n",
    "    return dict(total=total,ann=ann,sharpe=sharpe,max_dd=mdd)\n",
    "def z(df): return df.sub(df.mean(1),axis=0).div(df.std(1).replace(0,np.nan),axis=0)\n",
    "# 分数限制在当日点时宇宙内\n",
    "mte = mask.reindex(index=te_dates, columns=close.columns)\n",
    "zL = z(lgbm_pred.where(mte))\n",
    "zF = z(P5.reindex(index=te_dates, columns=close.columns).where(mte))\n",
    "START_BT, END_BT = '2025-01-02', str(te_dates.max().date())\n",
    "def fmt(lab,bt): return f\"{lab:<26} 总 {bt['total']*100:>7.1f}%  年化 {bt['ann']*100:>6.1f}%  Sharpe {bt['sharpe']:>5.2f}  回撤 {bt['max_dd']*100:>6.1f}%\"\n",
    "print(fmt('A  基线 z(lgbm)', simple_backtest(zL.shift(1), close, START_BT, END_BT)))\n",
    "print(fmt('B  裸 Chronos z(fm5)', simple_backtest(zF.shift(1), close, START_BT, END_BT)))\n",
    "for g in (0.25, 0.5, 1.0):\n",
    "    sc=(zL + g*zF.fillna(0)).shift(1)\n",
    "    print(fmt(f'F{g}: +{g}x z(chronos)', simple_backtest(sc, close, START_BT, END_BT)))\n"))

cells.append(md("## 5. 下载结果"))
cells.append(code(
    "from google.colab import files\n",
    "files.download('chronos_features_honest.parquet')\n"))

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU",
                   "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}

OUT.write_text(json.dumps(nb, indent=1))
print("wrote", OUT, f"({len(cells)} cells)")
