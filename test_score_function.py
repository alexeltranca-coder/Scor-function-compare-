"""
test_score_function.py
======================
Unit tests for score_variant1 and score_variant2.
Run with:  python -m pytest test_score_function.py -v
"""

import math
import pytest
from score_function import score_variant1, score_variant2, _sigmoid, _mean, _std


# ---------------------------------------------------------------------------
# Helper tests
# ---------------------------------------------------------------------------

def test_mean_basic():
    assert _mean([1.0, 2.0, 3.0]) == pytest.approx(2.0)


def test_mean_empty_raises():
    with pytest.raises(ValueError):
        _mean([])


def test_std_constant_series():
    assert _std([5.0, 5.0, 5.0]) == pytest.approx(0.0)


def test_std_single_element():
    assert _std([1.0]) == 0.0


def test_sigmoid_zero():
    assert _sigmoid(0.0) == pytest.approx(0.5)


def test_sigmoid_large_positive():
    assert _sigmoid(100.0) == pytest.approx(1.0, abs=1e-6)


def test_sigmoid_large_negative():
    assert _sigmoid(-100.0) == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Variant 1 tests
# ---------------------------------------------------------------------------

RETURNS_60 = [0.001] * 60    # steady small positive drift


def test_v1_positive_trend_positive_score():
    score = score_variant1(RETURNS_60, short_window=5, long_window=20, vol_window=20)
    # Constant positive drift: momentum > 0, std = 0, net score is positive.
    assert score > 0


def test_v1_raises_on_short_series():
    with pytest.raises(ValueError):
        score_variant1([0.001] * 5, long_window=20)


def test_v1_zero_returns_zero_momentum():
    """With all-zero returns, momentum=0, mean_rev=0, std=0 → score=0."""
    score = score_variant1([0.0] * 60)
    assert score == pytest.approx(0.0)


def test_v1_higher_weight_on_momentum_increases_score():
    returns = [0.005] * 60
    low_w1 = score_variant1(returns, w1=0.1)
    high_w1 = score_variant1(returns, w1=0.9)
    assert high_w1 > low_w1


# ---------------------------------------------------------------------------
# Variant 2 tests
# ---------------------------------------------------------------------------

RETURNS_120 = [0.001] * 120


def test_v2_raises_on_short_series():
    with pytest.raises(ValueError):
        score_variant2([0.001] * 30, baseline_window=60)


def test_v2_zero_returns():
    """All-zero returns → both sigmoid outputs = 0.5, trend_quality = 0.25.
    sigma_current = sigma_baseline = 0 → vol_ratio = 0/epsilon = 0
    adaptive_penalty = log(1+0) = 0 → score = 0.6 * 0.25 = 0.15."""
    score = score_variant2([0.0] * 120)
    trend_quality = 0.5 * 0.5    # 0.25
    expected = 0.6 * trend_quality - 0.4 * math.log(1.0)
    assert score == pytest.approx(expected, rel=1e-5)


def test_v2_trend_quality_bounded():
    """V2 trend quality is bounded to [0, w1] regardless of return magnitude.
    V1 scales linearly — 100× larger returns produce a 100× larger score.
    """
    small_returns = [0.001] * 120
    large_returns = [0.10] * 120    # 100× larger

    v1_small = score_variant1(small_returns, short_window=5, long_window=20, vol_window=20)
    v1_large = score_variant1(large_returns, short_window=5, long_window=20, vol_window=20)
    v2_small = score_variant2(small_returns, short_window=5, long_window=20, vol_window=20)
    v2_large = score_variant2(large_returns, short_window=5, long_window=20, vol_window=20)

    # V1 scales linearly: 100× the return → ~100× the score
    assert v1_large == pytest.approx(100 * v1_small, rel=1e-5)

    # V2 trend quality (w1 * sigmoid_short * sigmoid_long) is strictly <= w1=0.6
    assert v2_large <= 0.6 + 1e-9

    # V2 ratio is much less than 100 (bounded, not linear)
    v2_ratio = abs(v2_large / v2_small) if v2_small != 0 else 0
    assert v2_ratio < 10, (
        f"V2 should be bounded — ratio of large/small scores ({v2_ratio:.1f}) "
        "should be much less than the 100× ratio of V1"
    )


def test_v2_high_vol_penalised():
    """Higher current volatility → lower V2 score."""
    low_vol = [0.001 if i % 2 == 0 else -0.001 for i in range(120)]
    high_vol = [0.01 if i % 2 == 0 else -0.01 for i in range(120)]

    score_low = score_variant2(low_vol)
    score_high = score_variant2(high_vol)
    assert score_low > score_high
