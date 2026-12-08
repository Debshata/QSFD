"""Shared helpers for Layer 3: transpilation, resource metrics, noise models, binomial intervals."""
from __future__ import annotations

import math

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

BASIS = ["cx", "rz", "sx", "x"]  # generic all-to-all compilation target


def metrics(qc: QuantumCircuit) -> dict:
    """Resource counts of a (transpiled) circuit: width, depth, two-qubit depth and gate counts."""
    ops = dict(qc.count_ops())
    two_q = sum(c for g, c in ops.items() if g in ("cx", "cz", "ecr", "swap", "rzz"))
    two_q_depth = qc.depth(lambda inst: inst.operation.num_qubits == 2)
    active = {qc.find_bit(q).index for inst in qc.data for q in inst.qubits}
    return {"num_qubits": qc.num_qubits, "active_qubits": len(active), "depth": qc.depth(),
            "two_qubit_depth": two_q_depth, "two_qubit_gates": two_q,
            "one_qubit_gates": sum(c for g, c in ops.items() if g not in ("cx", "cz", "ecr", "swap", "rzz", "measure", "barrier")),
            "ops": {k: int(v) for k, v in ops.items()}}


def generic_transpile(qc: QuantumCircuit, seed: int = 7, opt: int = 1) -> QuantumCircuit:
    """Compile to {cx, rz, sx, x} with all-to-all connectivity (no routing overhead)."""
    return transpile(qc, basis_gates=BASIS, optimization_level=opt, seed_transpiler=seed)


def depolarizing_model(p2: float, p1: float | None = None, readout: float | None = None) -> NoiseModel | None:
    """Uniform depolarizing noise: p2 on cx, p1 (default p2/10) on 1-qubit gates, symmetric readout flip (default p2).

    The 10:1 two-to-one-qubit ratio mirrors typical superconducting calibration data; values are
    recorded with every result so the model stays interpretable.
    """
    if p2 <= 0:
        return None
    p1 = p2 / 10 if p1 is None else p1
    readout = p2 if readout is None else readout
    nm = NoiseModel(basis_gates=BASIS)
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["rz", "sx", "x"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    if readout > 0:
        nm.add_all_qubit_readout_error(ReadoutError([[1 - readout, readout], [readout, 1 - readout]]))
    return nm


def run_counts(qc: QuantumCircuit, shots: int, seed: int, noise: NoiseModel | None = None) -> dict:
    """Run an already-transpiled circuit on Aer (ideal when noise is None)."""
    sim = AerSimulator(noise_model=noise) if noise else AerSimulator()
    return sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def total_variation(p: dict, q: dict) -> float:
    """Total variation distance between two outcome distributions (counts or probabilities)."""
    sp, sq = sum(p.values()) or 1, sum(q.values()) or 1
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0) / sp - q.get(k, 0) / sq) for k in keys)
