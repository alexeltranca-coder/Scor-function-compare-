"""
compare.py
==========
Runs both scoring-function variants on synthetic market-like return series
and prints a side-by-side comparison so you can evaluate which variant fits
your intended use-case better.

Usage
-----
    python compare.py

Output
------
For each test scenario (bull trend, bear trend, choppy/sideways, spike event)
the script prints:
  * Variant 1 score  (classic linear)
  * Variant 2 score  (adaptive non-linear)
  * A brief qualitative verdict
"""

import math
import random
from score_function import score_variant1, score_variant2

# ---------------------------------------------------------------------------
# Synthetic data generators
# ---------------------------------------------------------------------------

def _generate_returns(
    n: int,
    drift: float = 0.0,
    volatility: float = 0.01,
    seed: int = 42,
) -> list:
    """Generate *n* normally-distributed returns with given drift and vol."""
    rng = random.Random(seed)
    return [rng.gauss(drift, volatility) for _ in range(n)]


def _inject_spike(returns: list, position: int = -1, magnitude: float = 0.10) -> list:
    """Return a copy of *returns* with a single large spike at *position*."""
    modified = list(returns)
    modified[position] = magnitude
    return modified


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

SCENARIOS = {
    "Bull trend (steady uptrend)": _generate_returns(
        120, drift=0.0008, volatility=0.008
    ),
    "Bear trend (steady downtrend)": _generate_returns(
        120, drift=-0.0008, volatility=0.008
    ),
    "Choppy / sideways market": _generate_returns(
        120, drift=0.0, volatility=0.015
    ),
    "Spike event (one-off large move at end)": _inject_spike(
        _generate_returns(120, drift=0.0002, volatility=0.008),
        position=-1,
        magnitude=0.08,
    ),
    "High-volatility regime (2022-style stress)": _generate_returns(
        120, drift=-0.0003, volatility=0.025
    ),
}

# ---------------------------------------------------------------------------
# Scoring parameters (kept identical for a fair comparison)
# ---------------------------------------------------------------------------

COMMON_PARAMS = dict(
    short_window=5,
    long_window=20,
    vol_window=20,
)

V2_EXTRA = dict(
    baseline_window=60,
    sigmoid_scale=100.0,
)


def _verdict(v1: float, v2: float) -> str:
    diff = v2 - v1
    if abs(diff) < 0.005:
        return "Similar result — both variants agree."
    elif diff > 0:
        return "Variant 2 gives a HIGHER (more optimistic) score."
    else:
        return "Variant 2 gives a LOWER (more conservative) score."


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    separator = "-" * 60
    print("=" * 60)
    print("  Scoring Function Comparison — 2026 Market Alignment")
    print("=" * 60)

    for name, returns in SCENARIOS.items():
        v1 = score_variant1(returns, **COMMON_PARAMS)
        v2 = score_variant2(returns, **COMMON_PARAMS, **V2_EXTRA)
        verdict = _verdict(v1, v2)

        print(f"\nScenario : {name}")
        print(separator)
        print(f"  Variant 1 (linear)          : {v1:+.6f}")
        print(f"  Variant 2 (adaptive/non-lin): {v2:+.6f}")
        print(f"  Verdict  : {verdict}")

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(
        "Variant 2 is recommended for 2026 market conditions because:\n"
        "  1. The sigmoid gate prevents single large spikes from\n"
        "     artificially inflating the momentum signal.\n"
        "  2. The regime-relative volatility penalty correctly\n"
        "     distinguishes a structurally high-vol era from genuine\n"
        "     stress, avoiding over-penalising normal market noise.\n"
        "  3. The trend-quality multiplier (short * long sigmoid) only\n"
        "     rewards momentum that is *persistent* across horizons,\n"
        "     which is especially important in the macro-driven,\n"
        "     higher-uncertainty environment expected in 2026."
    )


if __name__ == "__main__":
    main()
