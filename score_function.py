"""
score_function.py
=================
Two scoring-function variants for evaluating financial market signals.

Variant 1 — Classic weighted linear score
------------------------------------------
Uses a simple weighted sum of normalised indicators:
  score = w1*momentum + w2*mean_reversion + w3*volatility_penalty

Variant 2 — Adaptive non-linear score (recommended for 2026 conditions)
------------------------------------------------------------------------
Extends Variant 1 with:
  * Sigmoid-gated momentum (reduces noise from sharp, short-lived spikes)
  * Regime-aware volatility adjustment (scales penalty by the VIX-equivalent
    relative to a rolling baseline, rather than using a fixed penalty)
  * Trend-quality filter (only rewards momentum that is consistent across
    multiple look-back horizons, reflecting the higher macro uncertainty of
    the current cycle)

Mathematical definitions
------------------------
Let:
  r_i   = return over period i
  σ     = rolling standard deviation of returns (window = vol_window)
  σ_base = long-run baseline volatility

Variant 1:
  momentum         = mean(r_i,  i in short_window)
  mean_rev         = -mean(r_i, i in long_window)      # contrarian component
  vol_penalty      = σ
  score_v1 = w1*momentum + w2*mean_rev - w3*vol_penalty

Variant 2:
  momentum_s       = sigmoid(scale * mean(r_i, i in short_window))
  momentum_l       = sigmoid(scale * mean(r_i, i in long_window))
  trend_quality    = momentum_s * momentum_l            # consistent trend
  vol_ratio        = σ / max(σ_base, ε)
  adaptive_penalty = log(1 + vol_ratio)                # sub-linear; less harsh
  score_v2 = w1*trend_quality - w2*adaptive_penalty
"""

import math
from typing import Sequence


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of *values*."""
    if not values:
        raise ValueError("Cannot compute mean of an empty sequence.")
    return sum(values) / len(values)


def _std(values: Sequence[float]) -> float:
    """Return the population standard deviation of *values*."""
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    variance = sum((x - m) ** 2 for x in values) / len(values)
    return math.sqrt(variance)


def _sigmoid(x: float, scale: float = 1.0) -> float:
    """Sigmoid function: 1 / (1 + exp(-scale * x)), centred on 0."""
    return 1.0 / (1.0 + math.exp(-scale * x))


# ---------------------------------------------------------------------------
# Variant 1 — Classic weighted linear score
# ---------------------------------------------------------------------------

def score_variant1(
    returns: Sequence[float],
    short_window: int = 5,
    long_window: int = 20,
    vol_window: int = 20,
    w1: float = 0.5,
    w2: float = 0.3,
    w3: float = 0.2,
) -> float:
    """
    Classic linear scoring function.

    Parameters
    ----------
    returns      : Sequence of periodic returns (most-recent last).
    short_window : Look-back periods for short-term momentum.
    long_window  : Look-back periods for mean-reversion component.
    vol_window   : Look-back periods for volatility estimate.
    w1, w2, w3   : Weights for momentum, mean-reversion, and vol penalty.

    Returns
    -------
    float : Score (higher is more favourable).
    """
    if len(returns) < long_window:
        raise ValueError(
            f"Need at least {long_window} return observations; "
            f"got {len(returns)}."
        )

    recent = list(returns[-short_window:])
    medium = list(returns[-long_window:])
    vol_sample = list(returns[-vol_window:])

    momentum = _mean(recent)
    mean_rev = -_mean(medium)          # contrarian: negative long-term drift
    vol_penalty = _std(vol_sample)

    return w1 * momentum + w2 * mean_rev - w3 * vol_penalty


# ---------------------------------------------------------------------------
# Variant 2 — Adaptive non-linear score (2026-aligned)
# ---------------------------------------------------------------------------

def score_variant2(
    returns: Sequence[float],
    short_window: int = 5,
    long_window: int = 20,
    vol_window: int = 20,
    baseline_window: int = 60,
    sigmoid_scale: float = 100.0,
    w1: float = 0.6,
    w2: float = 0.4,
    epsilon: float = 1e-8,
) -> float:
    """
    Adaptive non-linear scoring function — better suited to 2026 conditions.

    Improvements over Variant 1
    ---------------------------
    * Sigmoid gating suppresses noisy, one-off return spikes.
    * Trend-quality factor (product of short and long sigmoid) rewards only
      momentum that is *consistently* present across horizons.
    * Sub-linear (log) volatility penalty is less punishing during ordinary
      elevated-vol regimes while remaining sensitive to extreme stress.
    * Regime-relative volatility (vol / baseline) avoids penalising a
      structurally higher-vol environment that is still *normal* for that era.

    Parameters
    ----------
    returns          : Sequence of periodic returns (most-recent last).
    short_window     : Look-back for short-term momentum.
    long_window      : Look-back for trend-quality cross-check.
    vol_window       : Look-back for current volatility estimate.
    baseline_window  : Look-back for long-run baseline volatility.
    sigmoid_scale    : Sensitivity of the sigmoid gate (larger = steeper).
    w1, w2           : Weights for trend quality and adaptive vol penalty.
    epsilon          : Small constant to avoid division by zero.

    Returns
    -------
    float : Score (higher is more favourable).
    """
    if len(returns) < baseline_window:
        raise ValueError(
            f"Need at least {baseline_window} return observations; "
            f"got {len(returns)}."
        )

    recent = list(returns[-short_window:])
    medium = list(returns[-long_window:])
    vol_sample = list(returns[-vol_window:])
    baseline_sample = list(returns[-baseline_window:])

    # Sigmoid-gated momentum over two horizons
    mom_short = _sigmoid(_mean(recent), scale=sigmoid_scale)
    mom_long = _sigmoid(_mean(medium), scale=sigmoid_scale)

    # Trend quality: high only when both horizons agree
    trend_quality = mom_short * mom_long

    # Regime-relative, sub-linear volatility penalty
    sigma_current = _std(vol_sample)
    sigma_baseline = max(_std(baseline_sample), epsilon)
    vol_ratio = sigma_current / sigma_baseline
    adaptive_penalty = math.log(1.0 + vol_ratio)

    return w1 * trend_quality - w2 * adaptive_penalty
