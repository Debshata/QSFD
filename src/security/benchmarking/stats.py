"""Summary statistics for latency samples, including a percentile bootstrap CI for the median."""
from __future__ import annotations

import numpy as np


def bootstrap_median_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap (1 - alpha) CI of the median. Returns (nan, nan) for n < 3."""
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    return float(np.quantile(meds, alpha / 2)), float(np.quantile(meds, 1 - alpha / 2))


def summarize(x) -> dict:
    """n, mean, median, SD, min, max, P95 and bootstrap 95% CI of the median (all in input units)."""
    x = np.asarray(x, dtype=float)
    lo, hi = bootstrap_median_ci(x)
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "min": float(x.min()),
        "max": float(x.max()),
        "p95": float(np.percentile(x, 95)),
        "median_ci95_low": lo,
        "median_ci95_high": hi,
    }
