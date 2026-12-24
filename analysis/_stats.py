"""95% intervals for analysis tables (NumPy only).

Wilson intervals describe a binomial working model within an op. Aggregate
intervals resample whole ops, preserving dependence among an op's cases, dtypes
and runs. They estimate the pooled case-weighted rate, not the mean op rate.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

_Z95 = 1.959963984540054


def _counts(successes: int, total: int) -> None:
    if (not isinstance(successes, (int, np.integer))
            or not isinstance(total, (int, np.integer))
            or not 0 <= successes <= total):
        raise ValueError("counts must be integers with 0 <= successes <= total")


def wilson(successes: int, total: int) -> tuple[float, float] | None:
    """Two-sided 95% Wilson score interval; no observations means unavailable."""
    _counts(successes, total)
    if total == 0:
        return None
    p = successes / total
    z2 = _Z95 ** 2
    center = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = _Z95 * math.sqrt(p * (1 - p) / total + z2 / (4 * total ** 2)) / (1 + z2 / total)
    return max(0.0, center - half), min(1.0, center + half)


def cluster_bootstrap(
    clusters: Iterable[tuple[int, int]], *, seed: int = 0, resamples: int = 10_000,
) -> tuple[float, float] | None:
    """Percentile 95% CI for sum(successes)/sum(total), resampling ops.

    Each pair is one *whole op*, with all its cases combined. Zero-size ops are
    ignored. Fewer than two observed ops cannot estimate between-op uncertainty.
    A local RNG keeps repeated calls deterministic and leaves global RNG alone.
    """
    if not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    observed = []
    for successes, total in clusters:
        _counts(successes, total)
        if total:
            observed.append((successes, total))
    if len(observed) < 2:
        return None
    counts = np.asarray(observed, dtype=float)
    rng = np.random.default_rng(seed)
    rates = np.empty(resamples)
    # Bound temporary allocations even when many ops are supplied.
    for start in range(0, resamples, 256):
        stop = min(start + 256, resamples)
        draw = rng.integers(len(counts), size=(stop - start, len(counts)))
        sums = counts[draw].sum(axis=1)
        rates[start:stop] = sums[:, 0] / sums[:, 1]
    low, high = np.quantile(rates, [0.025, 0.975])
    return float(low), float(high)


def interval_text(interval: tuple[float, float] | None) -> str:
    """Common rendering for a percentage interval, including missing data."""
    if interval is None:
        return "95% CI unavailable"
    low, high = interval
    return f"95% CI [{100 * low:.1f}%, {100 * high:.1f}%]"
