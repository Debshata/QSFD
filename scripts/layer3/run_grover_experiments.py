"""Layer 3 Grover experiments L3-E6..E9 and E11 (see docs/research/layer3/EXPERIMENT_PROTOCOL.md).

Outputs
  results/layer3/raw/grover_counts.json             raw counts with provenance
  results/layer3/processed/grover_historical.csv    E6 historical 2-qubit reproduction vs stored hardware
  results/layer3/processed/grover_iterations.csv    E8 iteration sweep (ideal)
  results/layer3/processed/grover_scaling.csv       E7 + E9 scaling under ideal / depolarizing / FakeMarrakesh noise
  results/layer3/processed/grover_queries.csv       E11 classical vs Grover oracle queries
Usage: python scripts/layer3/run_grover_experiments.py [--seeds 5 --shots 2048]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qiskit import QuantumCircuit, transpile  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh  # noqa: E402

from experiment_common import PROC, RAW, ROOT, provenance, write_csv, write_json  # noqa: E402
from src.quantum_attacks import circuit_tools as T  # noqa: E402
from src.quantum_attacks import grover as G  # noqa: E402

NOISE_GRID = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
SIZES_SCALING = [2, 3, 4, 5, 6]
SIZES_ITER = [2, 3, 4, 5]


def marked_states(n: int) -> list[str]:
    """Three fixed marked states per size: all ones, all zeros and an alternating pattern."""
    alt = "".join("10"[i % 2] for i in range(n))
    return list(dict.fromkeys(["1" * n, "0" * n, alt]))


def historical_circuit() -> QuantumCircuit:
    """The exact circuit of scripts/ibm_quantum/hw_common.py::grover (marked |11>), copied to avoid importing a script."""
    qc = QuantumCircuit(2, 2)
    qc.h([0, 1]); qc.cz(0, 1)
    qc.h([0, 1]); qc.x([0, 1]); qc.cz(0, 1); qc.x([0, 1]); qc.h([0, 1])
    qc.measure([0, 1], [0, 1])
    return qc


def block(tqc, marked, seeds, shots, noise=None, sim=None):
    """Run over seeds and return per-seed counts plus pooled success statistics."""
    recs, succ = [], []
    for sd in seeds:
        counts = (sim.run(tqc, shots=shots, seed_simulator=sd).result().get_counts() if sim is not None
                  else T.run_counts(tqc, shots, sd, noise))
        recs.append({"seed": sd, "counts": counts})
        succ.append(G.success_from_counts(counts, marked))
    k = sum(r["counts"].get(marked, 0) for r in recs)
    tot = shots * len(seeds)
    lo, hi = T.wilson(k, tot)
    return recs, {"n_seeds": len(seeds), "shots_per_seed": shots, "success_pooled": k / tot,
                  "success_mean": float(np.mean(succ)), "success_sd": float(np.std(succ, ddof=1)),
                  "success_ci95_low": lo, "success_ci95_high": hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--shots", type=int, default=2048)
    a_ = ap.parse_args()
    seeds = list(range(1, a_.seeds + 1))
    raw = {"provenance": provenance("L3-E6..E9,E11", seeds=seeds, shots=a_.shots, transpiler_seed=7, optimization_level=1,
                                    basis=T.BASIS, noise_grid_p2=NOISE_GRID, p1_rule="p2/10", readout_rule="p2",
                                    backend_noise="FakeMarrakesh (optimization_level=3)"), "runs": []}
    be = FakeMarrakesh()
    bsim = AerSimulator.from_backend(be)

    # E6: historical 2-qubit circuit. Stored hardware values are read, never rewritten.
    hist = historical_circuit()
    assert np.allclose(Statevector(hist.remove_final_measurements(inplace=False)).probabilities(),
                       Statevector(G.grover_circuit(2, "11", 1, measure=False)).probabilities()), "historical != generic oracle"
    hrows = []
    for label, tq, kw in (("ideal", T.generic_transpile(hist), {}),
                          ("FakeMarrakesh_opt1", transpile(hist, be, optimization_level=1, seed_transpiler=20261008, initial_layout=[135, 139]), {"sim": bsim})):
        recs, st = block(tq, "11", seeds, a_.shots, **kw)
        raw["runs"].append({"experiment_id": "L3-E6", "config": label, "records": recs})
        hrows.append({"source": f"QSFD simulation 2026-12-08 ({label})", **st})
    with open(ROOT / "results/ibm_quantum/hardware_grover_summary.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hrows.append({"source": f"historical IBM hardware ibm_marrakesh, opt_level {r['opt_level']} (2026-10-07, 5 jobs)",
                          "n_seeds": r["n_jobs"], "shots_per_seed": 2048, "success_pooled": float(r["mean_success"]),
                          "success_mean": float(r["mean_success"]), "success_sd": float(r["std"]),
                          "success_ci95_low": float(r["ci95_low"]), "success_ci95_high": float(r["ci95_high"])})
    write_csv(PROC / "grover_historical.csv", hrows)
    print("E6 done", flush=True)

    # E8: iteration sweep under ideal simulation, including iterations past the optimum.
    irows = []
    for n in SIZES_ITER:
        k_opt = G.optimal_iterations(n)
        for marked in marked_states(n):
            for k in range(0, 2 * k_opt + 2):
                tq = T.generic_transpile(G.grover_circuit(n, marked, k))
                recs, st = block(tq, marked, seeds, a_.shots)
                raw["runs"].append({"experiment_id": "L3-E8", "n": n, "marked": marked, "k": k, "records": recs})
                irows.append({"n": n, "N": 2 ** n, "marked": marked, "k": k, "k_opt": k_opt, "regime":
                              "zero" if k == 0 else "below" if k < k_opt else "optimal" if k == k_opt else "above",
                              "theory_success": G.theoretical_success(n, k), "oracle_calls": k, **st})
        print(f"E8 n={n} done", flush=True)
    write_csv(PROC / "grover_iterations.csv", irows)

    # E7 + E9: scaling at k_opt under ideal, depolarizing and backend-derived noise.
    srows = []
    for n in SIZES_SCALING:
        k_opt = G.optimal_iterations(n)
        for marked in marked_states(n):
            qc = G.grover_circuit(n, marked, k_opt)
            tq = T.generic_transpile(qc)
            m = T.metrics(tq)
            for p2 in NOISE_GRID:
                recs, st = block(tq, marked, seeds, a_.shots, noise=T.depolarizing_model(p2))
                raw["runs"].append({"experiment_id": "L3-E7/E9", "n": n, "marked": marked, "k": k_opt,
                                    "noise": {"model": "depolarizing", "p2": p2}, "records": recs})
                srows.append({"n": n, "N": 2 ** n, "marked": marked, "k_opt": k_opt, "noise_model": "depolarizing" if p2 else "ideal",
                              "p2": p2, "theory_success": G.theoretical_success(n, k_opt), "random_guess": 2 ** -n,
                              **{k: m[k] for k in ("depth", "two_qubit_depth", "two_qubit_gates", "one_qubit_gates")}, **st})
            bq = transpile(qc, be, optimization_level=3, seed_transpiler=7)
            bm = T.metrics(bq)
            recs, st = block(bq, marked, seeds, a_.shots, sim=bsim)
            raw["runs"].append({"experiment_id": "L3-E9", "n": n, "marked": marked, "k": k_opt,
                                "noise": {"model": "FakeMarrakesh"}, "records": recs})
            srows.append({"n": n, "N": 2 ** n, "marked": marked, "k_opt": k_opt, "noise_model": "FakeMarrakesh", "p2": "",
                          "theory_success": G.theoretical_success(n, k_opt), "random_guess": 2 ** -n,
                          **{k: bm[k] for k in ("depth", "two_qubit_depth", "two_qubit_gates", "one_qubit_gates")}, **st})
        print(f"E7/E9 n={n} done", flush=True)
    write_csv(PROC / "grover_scaling.csv", srows)

    # E11: oracle queries. Theory is kept separate from measured success; no wall-clock comparison is made.
    qrows = []
    for n in SIZES_SCALING:
        k_opt = G.optimal_iterations(n)
        ideal = [r for r in srows if r["n"] == n and r["noise_model"] == "ideal"]
        p_ideal = float(np.mean([r["success_pooled"] for r in ideal]))
        q = G.classical_queries(n)
        qrows.append({"n": n, **q, "grover_oracle_calls": k_opt, "grover_theory_success": G.theoretical_success(n, k_opt),
                      "grover_measured_success_ideal": p_ideal,
                      "grover_expected_calls_per_success": k_opt / p_ideal if p_ideal else float("inf"),
                      "sqrt_N": 2 ** (n / 2), "ratio_classical_expected_to_grover": q["classical_expected"] / k_opt})
    write_csv(PROC / "grover_queries.csv", qrows)
    write_json(RAW / "grover_counts.json", raw)
    print("wrote", PROC)


if __name__ == "__main__":
    main()
