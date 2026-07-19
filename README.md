# Chronos Equity Overlay — a rigorous null result

Does a pretrained time-series foundation model add alpha to a cross-sectional
equity ranker? This repo tests the hypothesis honestly and reports the answer:
**no** — a zero-shot [Chronos-Bolt](https://github.com/amazon-science/chronos-forecasting)
overlay does not beat the 18-feature LightGBM baseline on next-week US-equity
returns, once leakage is properly controlled.

Publishing the negative result — with the methodology that makes it trustworthy —
is the point.

## The idea

Score-layer overlay (no retraining), same shape as any tilt:

```
final = z(lgbm) + γ · z(chronos_pred5)      γ ∈ {0.25, 0.5}
```

Chronos-Bolt (Amazon, Nov 2024) is prompted zero-shot with each stock's trailing
252-day returns to "forecast" the next 5–10 days; that forecast is z-scored and
added to the baseline rank.

```mermaid
flowchart LR
  H["252-day return window<br/>(as of day t, nothing forward)"] --> C["Chronos-Bolt (zero-shot)<br/>amazon/chronos-bolt-base"]
  C --> P["5–10d forecast → z(chronos_pred5)"]
  L["LightGBM baseline → z(lgbm)"] --> S
  P --> S["final = z(lgbm) + γ·z(chronos)<br/>γ ∈ {0.25, 0.5}"]
  S --> E["Daily rank-IC, 2025-01-02 →<br/>same footing as baseline"]
  E --> V{"Beats baseline?"}
  V -->|"No"| N["Null result ✔<br/>a vol/level predictor, not a return edge"]
```

The comparison is deliberately rigged *against* finding an edge: same universe,
same out-of-sample window, predictions only after the checkpoint's data cutoff.

## The leakage protocol (the whole ballgame)

A model released in late 2024 may have *seen* pre-2024 market data in pretraining,
so any "prediction" over that window is potentially memorization. The experiments
are built around that risk:

1. Checkpoint pinned to `amazon/chronos-bolt-base` (never bumped — newer = later data cutoff = shorter clean window).
2. Predictions and backtests **only after 2025-01-02**.
3. Zero-shot, no fine-tuning (don't introduce label leakage yourself).
4. Chronos features never enter LGBM training — score-overlay only.
5. Each prediction input = that day and the prior 252 days, nothing forward.

## Layout

| Folder | What |
|--------|------|
| [`colab_chronos/`](colab_chronos/) | The overlay experiment: inference notebooks, `evaluate_chronos.py`, and `_base18_ic_same_footing.py` — which measures the baseline's IC **on exactly the same footing** (same universe, same 2025→ OOS window, same daily rank-IC) so the comparison is apples-to-apples. |
| [`colab_chronos_honest/`](colab_chronos_honest/) | The survivorship-bias-free redo: `build_honest_panel.py` assembles a with-delistings panel, `gen_notebook.py` emits the Colab notebook, `chronos_honest.ipynb` runs it. |

Each subfolder has its own README with the specifics.

## Running

Chronos inference is meant for a GPU Colab runtime. The pretrained weights are **not**
vendored here (they're ~780 MB and belong to Amazon) — the notebooks pull
`amazon/chronos-bolt-base` from Hugging Face. Bring your own price panels; point the
`DATA_DIR` / `PANELS_DIR` env vars at them.

```bash
pip install -r requirements.txt
DATA_DIR=./data python colab_chronos/_base18_ic_same_footing.py    # baseline IC, same footing
```

## Takeaway

A capable general-purpose forecaster, applied zero-shot and honestly, is a
volatility/level predictor — not a cross-sectional return edge. The disciplined
part is *proving* that instead of finding a leaked backtest that says otherwise.

## License

MIT — see [LICENSE](LICENSE).
