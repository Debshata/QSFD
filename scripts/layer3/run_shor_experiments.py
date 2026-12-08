"""Layer 3 Shor experiments L3-E1..E4 (see docs/research/layer3/EXPERIMENT_PROTOCOL.md).

Outputs
  results/layer3/raw/shor_counts.json            every run's raw counts with provenance
  results/layer3/processed/shor_ideal.csv        E1/E2 per construction x base
  results/layer3/processed/shor_noise.csv        E3 per construction x noise level
  results/layer3/processed/shor_resources.csv    E4 circuit resources
Usage: python scripts/layer3/run_shor_experiments.py [--seeds 10 --shots 2048]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qiskit import transpile  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh  # noqa: E402

from experiment_common import PROC, RAW, provenance, write_csv, write_json  # noqa: E402
from src.quantum_attacks import circuit_tools as T  # noqa: E402
from src.quantum_attacks import shor as S  # noqa: E402

NOISE_GRID = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]


def uniform_baseline(a, n, n_count):
    """Factoring and order rates if every phase-register value were equally likely (pure noise)."""
    u = {format(m, f"0{n_count}b"): 1 for m in range(2 ** n_count)}
    s = S.summarize_counts(u, n_count, a, n)
    return s["factor_rate"], s["order_rate"]


def theory_rates(a, n, n_count):
    """Exact ideal factoring/order rates from the analytic QPE distribution."""
    dist = S.ideal_phase_distribution(a, n, n_count)
    big = 10 ** 6
    s = S.summarize_counts({k: round(v * big) for k, v in dist.items()}, n_count, a, n)
    return s["factor_rate"], s["order_rate"], dist


def seed_block(tqc, a, n, n_count, seeds, shots, noise=None, sim=None, ideal_dist=None):
    """Run one configuration over several seed-blocks; return per-block records and pooled stats.

    `sim`, if given, is a backend whose noise model is used (e.g. FakeMarrakesh)."""
    recs, fac, order, tvd = [], [], [], []
    blocks = None
    if noise is not None or sim is not None:
        # Noisy runs: evolve the density matrix once, draw all shots with per-shot memory, then
        # split them into equal seed-blocks. Statistically equivalent to independent runs, and
        # avoids re-simulating thousands of noisy gates per block.
        dm = (AerSimulator.from_backend(sim, method="density_matrix") if sim is not None  # sim is a backend here
              else AerSimulator(method="density_matrix", noise_model=noise))
        mem = dm.run(tqc, shots=shots * len(seeds), seed_simulator=seeds[0], memory=True).result().get_memory()
        blocks = [mem[i * shots:(i + 1) * shots] for i in range(len(seeds))]
    for i, sd in enumerate(seeds):
        if blocks is not None:
            counts = {}
            for b in blocks[i]:
                counts[b] = counts.get(b, 0) + 1
        else:
            counts = T.run_counts(tqc, shots, sd, noise)
        s = S.summarize_counts(counts, n_count, a, n)
        fac.append(s["factor_rate"]); order.append(s["order_rate"])
        tvd.append(T.total_variation(counts, ideal_dist) if ideal_dist else float("nan"))
        recs.append({"seed": sd, "counts": counts, **{k: s[k] for k in ("factored", "order_recovered", "shots", "reasons")}})
    k_f = sum(r["factored"] for r in recs); k_o = sum(r["order_recovered"] for r in recs); tot = sum(r["shots"] for r in recs)
    lo, hi = T.wilson(k_f, tot)
    olo, ohi = T.wilson(k_o, tot)
    stats = {"n_seeds": len(seeds), "shots_per_seed": shots, "total_shots": tot,
             "factor_rate_mean": float(np.mean(fac)), "factor_rate_sd": float(np.std(fac, ddof=1)),
             "factor_rate_pooled": k_f / tot, "factor_ci95_low": lo, "factor_ci95_high": hi,
             "order_rate_mean": float(np.mean(order)), "order_rate_sd": float(np.std(order, ddof=1)),
             "order_ci95_low": olo, "order_ci95_high": ohi,
             "tvd_to_ideal_mean": float(np.mean(tvd)), "tvd_to_ideal_sd": float(np.std(tvd, ddof=1))}
    return recs, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--shots", type=int, default=2048)
    a_ = ap.parse_args()
    seeds = list(range(1, a_.seeds + 1))
    raw = {"provenance": provenance("L3-E1..E4", seeds=seeds, shots=a_.shots, transpiler_seed=7, optimization_level=1,
                                    basis=T.BASIS, noise_grid_p2=NOISE_GRID, p1_rule="p2/10", readout_rule="p2"),
           "runs": []}
    ideal_rows, noise_rows, res_rows = [], [], []

    # E1/E2: ideal order finding for every supported base, both constructions; plus generic N = 21.
    configs = [("compiled", 15, a) for a in S.COMPILED_BASES_15] + [("generic", 15, a) for a in S.COMPILED_BASES_15] + [("generic", 21, 2)]
    for cons, n, a in configs:
        n_count = 2 * n.bit_length()
        tqc = T.generic_transpile(S.order_finding_circuit(a, n, n_count, cons))
        th_f, th_o, dist = theory_rates(a, n, n_count)
        u_f, u_o = uniform_baseline(a, n, n_count)
        recs, st = seed_block(tqc, a, n, n_count, seeds, a_.shots, ideal_dist=dist)
        raw["runs"].append({"experiment_id": "L3-E1/E2", "construction": cons, "N": n, "a": a, "n_count": n_count, "noise": "ideal", "records": recs})
        ideal_rows.append({"construction": cons, "N": n, "a": a, "true_order": S.multiplicative_order(a, n), "n_count": n_count,
                           **st, "theory_factor_rate": th_f, "theory_order_rate": th_o,
                           "uniform_baseline_factor_rate": u_f, "uniform_baseline_order_rate": u_o})
        print(f"ideal {cons:8s} N={n} a={a:2d}  factor {st['factor_rate_pooled']:.3f} (theory {th_f:.3f}, uniform {u_f:.3f})", flush=True)

    # E3: controlled depolarizing noise, primary base a = 2, both constructions.
    a, n, n_count = 2, 15, 8
    th_f, th_o, dist = theory_rates(a, n, n_count)
    u_f, u_o = uniform_baseline(a, n, n_count)
    for cons in ("compiled", "generic"):
        tqc = T.generic_transpile(S.order_finding_circuit(a, n, n_count, cons))
        m = T.metrics(tqc)
        for p2 in NOISE_GRID:
            recs, st = seed_block(tqc, a, n, n_count, seeds, a_.shots, noise=T.depolarizing_model(p2), ideal_dist=dist)
            raw["runs"].append({"experiment_id": "L3-E3", "construction": cons, "N": n, "a": a, "n_count": n_count,
                                "noise": {"model": "depolarizing", "p2": p2, "p1": p2 / 10, "readout": p2}, "records": recs})
            noise_rows.append({"construction": cons, "noise_model": "depolarizing", "p2": p2, "two_qubit_gates": m["two_qubit_gates"],
                               "two_qubit_depth": m["two_qubit_depth"], "depth": m["depth"], **st,
                               "theory_factor_rate": th_f, "uniform_baseline_factor_rate": u_f, "uniform_baseline_order_rate": u_o})
            print(f"noise {cons:8s} p2={p2:<7} factor {st['factor_rate_pooled']:.3f} order {st['order_rate_mean']:.3f} TVD {st['tvd_to_ideal_mean']:.3f}", flush=True)

        # Backend-derived noise: same device family as the historical hardware runs.
        be = FakeMarrakesh()
        bq = transpile(S.order_finding_circuit(a, n, n_count, cons), be, optimization_level=3, seed_transpiler=7)
        bm = T.metrics(bq)
        if bm["active_qubits"] > 16:
            # Routing spreads the generic circuit over too many physical qubits for a density matrix
            # (memory 16^q bytes); recorded as infeasible rather than silently swapped for another method.
            noise_rows.append({"construction": cons, "noise_model": "FakeMarrakesh", "p2": "", "two_qubit_gates": bm["two_qubit_gates"],
                               "two_qubit_depth": bm["two_qubit_depth"], "depth": bm["depth"],
                               "note": f"not simulated: {bm['active_qubits']} active qubits exceed density-matrix memory"})
            print(f"noise {cons:8s} FakeMarrakesh skipped ({bm['active_qubits']} active qubits) 2q={bm['two_qubit_gates']}", flush=True)
            continue
        recs, st = seed_block(bq, a, n, n_count, seeds, a_.shots, sim=be, ideal_dist=dist)
        raw["runs"].append({"experiment_id": "L3-E3", "construction": cons, "N": n, "a": a, "n_count": n_count,
                            "noise": {"model": "FakeMarrakesh", "optimization_level": 3}, "records": recs})
        noise_rows.append({"construction": cons, "noise_model": "FakeMarrakesh", "p2": "", "two_qubit_gates": bm["two_qubit_gates"],
                           "two_qubit_depth": bm["two_qubit_depth"], "depth": bm["depth"], **st,
                           "theory_factor_rate": th_f, "uniform_baseline_factor_rate": u_f, "uniform_baseline_order_rate": u_o})
        print(f"noise {cons:8s} FakeMarrakesh factor {st['factor_rate_pooled']:.3f} TVD {st['tvd_to_ideal_mean']:.3f} 2q={bm['two_qubit_gates']}", flush=True)

    # E4: resources, all-to-all and on the FakeMarrakesh coupling map.
    be = FakeMarrakesh()
    for cons, n, a in [("compiled", 15, 2), ("generic", 15, 2), ("generic", 21, 2)]:
        qc = S.order_finding_circuit(a, n, None, cons)
        logical_cu = sum(1 for inst in qc.data if inst.operation.num_qubits > 1 and inst.operation.name != "measure")
        for target, tq in (("all_to_all", T.generic_transpile(qc)),
                           ("FakeMarrakesh", transpile(qc, be, optimization_level=3, seed_transpiler=7))):
            m = T.metrics(tq)
            res_rows.append({"construction": cons, "N": n, "a": a, "logical_qubits": qc.num_qubits,
                             "counting_qubits": 2 * n.bit_length(), "work_qubits": n.bit_length(),
                             "controlled_modmul_blocks": logical_cu - 1, "target": target,
                             **{k: v for k, v in m.items() if k != "ops"}, "ops": m["ops"]})
            print(f"resources {cons:8s} N={n} {target:13s} depth {m['depth']} 2q {m['two_qubit_gates']}", flush=True)

    write_json(RAW / "shor_counts.json", raw)
    write_csv(PROC / "shor_ideal.csv", ideal_rows)
    write_csv(PROC / "shor_noise.csv", noise_rows)
    write_csv(PROC / "shor_resources.csv", res_rows)
    print("wrote", PROC)


if __name__ == "__main__":
    main()
