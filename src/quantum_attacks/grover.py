"""Grover search over n qubits with a reusable single-marked-state phase oracle.

Oracle: flips the sign of exactly one computational basis state |w>. Diffusion: inversion
about the mean, 2|s><s| - I with |s> the uniform superposition. Both use a multi-controlled Z,
so the transpiled two-qubit cost grows quickly with n; that growth is part of what Layer 3 measures.

Bitstring convention: ``marked`` is written in Qiskit's measurement order (qubit n-1 leftmost),
so it can be compared directly with keys of ``get_counts()``.
"""
from __future__ import annotations

import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def _mcz(qc: QuantumCircuit, qubits: list[int]) -> None:
    """Multi-controlled Z on the given qubits (symmetric, so the choice of target does not matter)."""
    if len(qubits) == 1:
        qc.z(qubits[0])
        return
    qc.h(qubits[-1])
    qc.mcx(qubits[:-1], qubits[-1])
    qc.h(qubits[-1])


def phase_oracle(n: int, marked: str) -> QuantumCircuit:
    """Oracle O|x> = -|x> if x == marked else |x>."""
    if len(marked) != n or set(marked) - {"0", "1"}:
        raise ValueError(f"marked must be an {n}-bit string, got {marked!r}")
    qc = QuantumCircuit(n, name=f"oracle_{marked}")
    # Map |marked> to |1...1> so a single multi-controlled Z can tag it, then undo the mapping.
    zeros = [q for q in range(n) if marked[n - 1 - q] == "0"]
    if zeros:
        qc.x(zeros)
    _mcz(qc, list(range(n)))
    if zeros:
        qc.x(zeros)
    return qc


def diffusion(n: int) -> QuantumCircuit:
    """Inversion about the mean (up to a global phase)."""
    qc = QuantumCircuit(n, name="diffusion")
    qc.h(range(n))
    qc.x(range(n))
    _mcz(qc, list(range(n)))
    qc.x(range(n))
    qc.h(range(n))
    return qc


def optimal_iterations(n: int, n_marked: int = 1) -> int:
    """floor(pi / (4 theta)) with sin(theta) = sqrt(M / N): the iteration count that maximizes success."""
    theta = math.asin(math.sqrt(n_marked / 2 ** n))
    return max(0, math.floor(math.pi / (4 * theta)))


def theoretical_success(n: int, k: int, n_marked: int = 1) -> float:
    """sin^2((2k + 1) theta): ideal probability of measuring a marked state after k iterations."""
    theta = math.asin(math.sqrt(n_marked / 2 ** n))
    return math.sin((2 * k + 1) * theta) ** 2


def grover_circuit(n: int, marked: str, iterations: int, measure: bool = True) -> QuantumCircuit:
    """Uniform superposition followed by `iterations` rounds of oracle + diffusion."""
    qc = QuantumCircuit(n, n if measure else 0, name=f"grover_n{n}_k{iterations}_{marked}")
    qc.h(range(n))
    oracle, diff = phase_oracle(n, marked), diffusion(n)
    # Apply amplitude amplification only to the search register; there are no ancillas here.
    for _ in range(iterations):
        qc.compose(oracle, inplace=True)
        qc.compose(diff, inplace=True)
    if measure:
        qc.measure(range(n), range(n))
    return qc


def oracle_marks_only(n: int, marked: str) -> bool:
    """Check the oracle unitary is diag(+1, ..., -1 at marked, ..., +1) exactly."""
    u = Operator(phase_oracle(n, marked)).data
    expected = np.eye(2 ** n)
    expected[int(marked, 2), int(marked, 2)] = -1
    return bool(np.allclose(u, expected))


def success_from_counts(counts: dict, marked: str) -> float:
    """Fraction of shots that returned the marked bitstring."""
    tot = sum(counts.values())
    return counts.get(marked, 0) / tot if tot else 0.0


def classical_queries(n: int) -> dict:
    """Oracle queries for classical unstructured search over N = 2^n items with one marked item."""
    big = 2 ** n
    return {"N": big, "classical_worst": big - 1, "classical_expected": (big + 1) / 2}
