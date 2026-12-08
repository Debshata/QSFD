"""Layer 3 figures. Every figure is drawn from a CSV/JSON in results/layer3/ (no numbers typed in here).

Usage: python scripts/layer3/make_layer3_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.quantum_attacks import grover as G  # noqa: E402
from src.quantum_attacks import shor as S  # noqa: E402

PROC = ROOT / "results/layer3/processed"
TAB = ROOT / "results/layer3/tables"
FIG = ROOT / "results/layer3/figures"
FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def shor_phase_distribution():
    raw = json.load(open(ROOT / "results/layer3/raw/shor_counts.json", encoding="utf-8"))
    run = next(r for r in raw["runs"] if r["experiment_id"] == "L3-E1/E2" and r["construction"] == "compiled" and r["a"] == 2)
    counts = {}
    for rec in run["records"]:
        for k, v in rec["counts"].items():
            counts[k] = counts.get(k, 0) + v
    tot = sum(counts.values())
    theory = S.ideal_phase_distribution(2, 15, 8)
    xs = sorted(set(counts) | set(theory), key=lambda b: int(b, 2))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar([int(b, 2) for b in xs], [counts.get(b, 0) / tot for b in xs], width=3, label=f"measured (ideal Aer, {tot} shots)")
    ax.scatter([int(b, 2) for b in theory], list(theory.values()), color="k", marker="x", zorder=3, label="exact QPE distribution")
    for m in (0, 64, 128, 192):
        o = S.postprocess(m, 8, 2, 15)
        ax.annotate(f"m={m}\nr={o.candidate_order}\n{'factors 3x5' if o.factors else o.reason}", (m, 0.26), ha="center", fontsize=7)
    ax.set_xlabel("measured phase register value m (phase = m / 256)")
    ax.set_ylabel("probability")
    ax.set_ylim(0, 0.36)
    ax.set_title("Shor order finding, N = 15, a = 2 (compiled circuit, ideal simulation)")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "shor_phase_distribution.png")


def shor_noise():
    d = pd.read_csv(PROC / "shor_noise.csv")
    dep = d[d.noise_model == "depolarizing"].copy()
    dep["p2"] = dep.p2.astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for cons, mk in (("compiled", "o"), ("generic", "s")):
        g = dep[dep.construction == cons].sort_values("p2")
        x = g.p2.replace(0, 1e-4)
        axes[0].errorbar(x, g.factor_rate_pooled, yerr=[g.factor_rate_pooled - g.factor_ci95_low, g.factor_ci95_high - g.factor_rate_pooled],
                         marker=mk, capsize=2, label=f"{cons}: factoring rate ({int(g.two_qubit_gates.iloc[0])} CX)")
        axes[0].plot(x, g.order_rate_mean, marker=mk, ls=":", label=f"{cons}: order-recovery rate")
        axes[1].plot(x, g.tvd_to_ideal_mean, marker=mk, label=cons)
        fm = d[(d.noise_model == "FakeMarrakesh") & (d.construction == cons)]
        if len(fm):
            axes[1].axhline(fm.tvd_to_ideal_mean.iloc[0], ls="--", color="C0" if cons == "compiled" else "C1", lw=1,
                            label=f"{cons}: FakeMarrakesh noise")
    axes[0].axhline(dep.theory_factor_rate.iloc[0], color="k", lw=1, label="ideal theory 0.5")
    axes[0].axhline(dep.uniform_baseline_factor_rate.iloc[0], color="r", ls="--", lw=1, label="uniform-random baseline (factoring)")
    axes[0].axhline(dep.uniform_baseline_order_rate.iloc[0], color="r", ls=":", lw=1, label="uniform-random baseline (order)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("two-qubit depolarizing probability p2 (p1 = p2/10, readout = p2); 1e-4 = ideal")
    axes[0].set_ylabel("rate (pooled, Wilson 95% CI)")
    axes[0].set_title("Shor N = 15, a = 2 under noise")
    axes[0].legend(fontsize=6.5)
    axes[1].set_ylabel("total variation distance to exact ideal distribution")
    axes[1].set_title("Distance from the ideal output distribution")
    axes[1].legend(fontsize=7)
    save(fig, "shor_noise.png")


def grover_iterations():
    d = pd.read_csv(PROC / "grover_iterations.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (n, g) in enumerate(d.groupby("n")):
        agg = g.groupby("k").agg(mean=("success_pooled", "mean"), lo=("success_ci95_low", "min"), hi=("success_ci95_high", "max")).reset_index()
        kk = np.linspace(0, agg.k.max(), 200)
        th = [np.sin((2 * k + 1) * np.arcsin(2 ** (-n / 2))) ** 2 for k in kk]
        ax.plot(kk, th, color=f"C{i}", lw=1, alpha=0.6)
        ax.errorbar(agg.k, agg["mean"], yerr=[agg["mean"] - agg.lo, agg.hi - agg["mean"]], fmt="o", color=f"C{i}", capsize=2,
                    label=f"n = {n} (N = {2 ** n}), k_opt = {G.optimal_iterations(n)}")
    ax.set_xlabel("Grover iterations k (oracle calls)")
    ax.set_ylabel("marked-state probability")
    ax.set_title("Ideal Grover: measured (points, 3 marked states) vs sin^2((2k+1) theta) (lines)")
    ax.legend(fontsize=8)
    save(fig, "grover_iterations.png")


def grover_noise_scaling():
    d = pd.read_csv(PROC / "grover_scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for p2 in (0.0, 0.001, 0.005, 0.01, 0.05):
        g = d[(d.noise_model != "FakeMarrakesh") & (d.p2.astype(str).replace("", "nan").astype(float) == p2)].groupby("n").success_pooled.mean()
        axes[0].plot(g.index, g.values, marker="o", label="ideal" if p2 == 0 else f"p2 = {p2}")
    fm = d[d.noise_model == "FakeMarrakesh"].groupby("n").success_pooled.mean()
    axes[0].plot(fm.index, fm.values, marker="s", ls="--", color="k", label="FakeMarrakesh noise")
    ns = sorted(d.n.unique())
    axes[0].plot(ns, [2.0 ** -int(n) for n in ns], color="r", ls=":", label="random guess 1/N")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("search qubits n (N = 2^n), k = k_opt")
    axes[0].set_ylabel("success probability (mean of 3 marked states)")
    axes[0].set_title("Grover success vs search-space size")
    axes[0].legend(fontsize=7)
    for model, mk in (("depolarizing", "o"), ("FakeMarrakesh", "s")):
        sub = d[(d.noise_model == model) & ((d.p2.astype(str) == "0.005") if model == "depolarizing" else True)]
        g = sub.groupby("n").agg(cx=("two_qubit_gates", "mean"), s=("success_pooled", "mean"), rg=("random_guess", "first"))
        axes[1].plot(g.cx, g.s / g.rg, marker=mk, label="depolarizing p2 = 0.005" if model == "depolarizing" else "FakeMarrakesh")
        for n, row in g.iterrows():
            axes[1].annotate(f"n={n}", (row.cx, row.s / row.rg), fontsize=7)
    axes[1].axhline(1, color="r", ls=":", label="no better than random")
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("transpiled two-qubit gates")
    axes[1].set_ylabel("success / random-guess rate")
    axes[1].set_title("Amplification left after noise vs circuit size")
    axes[1].legend(fontsize=7)
    save(fig, "grover_noise_scaling.png")


def grover_historical():
    d = pd.read_csv(PROC / "grover_historical.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = [s.replace("historical IBM hardware ibm_marrakesh, ", "hardware ").replace(" (2026-10-07, 5 jobs)", "").replace("QSFD simulation 2026-12-08 ", "sim ") for s in d.source]
    ax.bar(range(len(d)), d.success_pooled, yerr=[d.success_pooled - d.success_ci95_low, d.success_ci95_high - d.success_pooled], capsize=3,
           color=["#4C72B0" if "sim" in l else "#C44E52" for l in labels])
    ax.set_xticks(range(len(d))); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0.9, 1.01)
    ax.set_ylabel("P(|11>)")
    ax.set_title("2-qubit Grover: new simulations vs stored historical hardware (unchanged)")
    save(fig, "grover_historical_comparison.png")


def toy_vs_literature():
    d = pd.read_csv(TAB / "toy_vs_literature_resources.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = ["#4C72B0" if s == "QSFD measurement" else "#C44E52" for s in d.source_type]
    for ax, col, lab in ((axes[0], "logical_qubits", "logical qubits"), (axes[1], "two_qubit_gates", "two-qubit gates (QSFD) / Toffoli count (literature)")):
        ax.barh(d["item"], d[col], color=colors)
        ax.set_xscale("log")
        ax.set_xlabel(lab + " (log)")
    axes[0].set_title("Blue: measured QSFD circuits.  Red: literature estimates")
    axes[1].set_title("Gate counts (different gate types; order of magnitude only)")
    save(fig, "toy_vs_literature_resources.png")


def queries():
    d = pd.read_csv(PROC / "grover_queries.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(d.N, d.classical_expected, marker="o", label="classical expected (N+1)/2")
    ax.plot(d.N, d.classical_worst, marker="o", ls="--", label="classical worst N-1")
    ax.plot(d.N, d.grover_oracle_calls, marker="s", label="Grover k_opt")
    ax.plot(d.N, d.grover_expected_calls_per_success, marker="^", ls=":", label="Grover k_opt / measured ideal success")
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xlabel("search-space size N"); ax.set_ylabel("oracle queries")
    ax.set_title("Oracle-query complexity (not runtime)")
    ax.legend(fontsize=8)
    save(fig, "grover_oracle_queries.png")


if __name__ == "__main__":
    shor_phase_distribution(); shor_noise(); grover_iterations(); grover_noise_scaling(); grover_historical(); toy_vs_literature(); queries()
