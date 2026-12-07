"""Re-analyse the existing raw PQC backend timings (results/layer2/pqcrypto_raw.csv).

No new measurements are taken. For every backend x algorithm x operation this writes the
summary statistics with a percentile-bootstrap 95% CI of the median, and for every
algorithm x operation measured on both backends the speedup

    speedup = reference median / optimized median

with a bootstrap 95% CI obtained by resampling each backend's sample independently.

Outputs: results/pqc/backend_summary.csv, results/pqc/backend_speedup.csv
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.security.benchmarking.stats import summarize  # noqa: E402

RAW = ROOT / "results/layer2/pqcrypto_raw.csv"
OUT = ROOT / "results/pqc"


def speedup_ci(ref, opt, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    r = np.median(rng.choice(ref, (n_boot, len(ref))), axis=1)
    o = np.median(rng.choice(opt, (n_boot, len(opt))), axis=1)
    ratio = r / o
    return float(np.quantile(ratio, 0.025)), float(np.quantile(ratio, 0.975))


def main():
    groups = defaultdict(list)
    with open(RAW, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[(row["backend"], row["algorithm"], row["operation"])].append(float(row["latency_ms"]))
    OUT.mkdir(parents=True, exist_ok=True)
    summ = [{"backend": b, "algorithm": a, "operation": o, **{k + ("_ms" if k != "n" else ""): v for k, v in summarize(x).items()}}
            for (b, a, o), x in sorted(groups.items())]
    sp = []
    for (b, a, o), ref in sorted(groups.items()):
        if b != "reference_python" or ("pqcrypto", a, o) not in groups:
            continue
        opt = np.array(groups[("pqcrypto", a, o)])
        ref = np.array(ref)
        lo, hi = speedup_ci(ref, opt)
        sp.append({"algorithm": a, "operation": o, "n_reference": len(ref), "n_optimized": len(opt),
                   "reference_median_ms": float(np.median(ref)), "optimized_median_ms": float(np.median(opt)),
                   "speedup": float(np.median(ref) / np.median(opt)), "speedup_ci95_low": lo, "speedup_ci95_high": hi,
                   "small_n_warning": len(ref) < 10})
    for name, rows in (("backend_summary.csv", summ), ("backend_speedup.csv", sp)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    s = [r["speedup"] for r in sp]
    print(f"{len(summ)} summary rows, {len(sp)} speedup rows, speedup range {min(s):.1f}x - {max(s):.1f}x")


if __name__ == "__main__":
    main()
