# Scor-function-compare

Comparing two scoring-function variants for financial market signals, with an
analysis of which is better aligned mathematically and logically for 2026 market
conditions.

---

## Files

| File | Description |
|------|-------------|
| `score_function.py` | Core module — implements **Variant 1** (classic linear) and **Variant 2** (adaptive non-linear) |
| `compare.py` | Runs both variants on synthetic scenarios and prints a side-by-side comparison |
| `test_score_function.py` | Unit tests (pytest) |

---

## Quick start

```bash
# Run the comparison
python compare.py

# Run the tests
python -m pytest test_score_function.py -v
```

---

## Variant 1 — Classic weighted linear score

```
score = w1 × momentum  +  w2 × mean_reversion  −  w3 × σ
```

* `momentum`       = mean return over a short window
* `mean_reversion` = negative mean return over a long window (contrarian term)
* `σ`              = rolling standard deviation (volatility penalty)

Simple and interpretable, but **unbounded**: large return spikes or extreme
volatility can distort the score arbitrarily.

---

## Variant 2 — Adaptive non-linear score (recommended for 2026)

```
score = w1 × (sigmoid_short × sigmoid_long)  −  w2 × log(1 + σ_current/σ_baseline)
```

where `sigmoid_short` and `sigmoid_long` are sigmoid-transformed momentum values
over the short and long windows respectively.

Key improvements over Variant 1:

1. **Sigmoid gating** — bounds the momentum contribution to `[0, w1]`;
   prevents isolated spikes from dominating the signal.
2. **Trend-quality filter** — product of short and long sigmoid rewards only
   momentum that is *consistent* across look-back horizons.
3. **Regime-relative volatility penalty** — uses `vol / baseline_vol` so that a
   structurally higher-vol era (e.g., post-2022) is not over-penalised compared
   to a calm period; the sub-linear `log(1+x)` form further reduces sensitivity
   to ordinary elevated volatility.

These properties make Variant 2 more robust in the macro-driven,
higher-uncertainty environment characteristic of 2026 market conditions.
