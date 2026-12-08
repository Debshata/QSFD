"""Shor's algorithm for small integers: order finding by quantum phase estimation plus
classical post-processing (continued fractions, order validation, gcd factor extraction).

Two modular-multiplication constructions are provided, and the difference matters:

* ``compiled`` - **Compiled/specialized educational Shor circuit for N = 15.** Multiplication by
  a mod 15 is written as a hand-derived SWAP/X network that is only valid for N = 15 and
  a in {2, 4, 7, 8, 11, 13}. Writing it requires knowing how a acts on residues mod 15, which a
  real attacker on an unknown N would not get for free. This is the construction used in most
  small hardware demonstrations.
* ``generic`` - **Generic permutation-unitary order finding.** Multiplication by a mod N is the
  exact permutation x -> a*x mod N on the work register (identity on x >= N), built for any small
  N and coprime a and synthesized by the transpiler. It needs no prior knowledge of the factors,
  but its synthesis cost grows exponentially with the register size, so it is not a scalable
  factoring circuit either. Scalable constructions (Beauregard 2003; Haner et al. 2017;
  Gidney & Ekera 2021) use reversible arithmetic instead.

Neither construction is a general-purpose factoring implementation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import QFTGate, UnitaryGate

COMPILED_BASES_15 = (2, 4, 7, 8, 11, 13)


# ---------------------------------------------------------------- classical helpers
def multiplicative_order(a: int, n: int) -> int:
    """Smallest r > 0 with a^r = 1 mod n (brute force; fine for toy n). Requires gcd(a, n) = 1."""
    if math.gcd(a, n) != 1:
        raise ValueError(f"a={a} is not coprime to N={n}")
    r, x = 1, a % n
    while x != 1:
        x = (x * a) % n
        r += 1
    return r


@dataclass
class ShotOutcome:
    """Classical post-processing result for one measured phase-register value."""

    measured: int
    phase: float
    candidate_order: int
    order_valid: bool          # a^r = 1 mod N
    order_correct: bool        # equals the true multiplicative order
    factors: tuple | None      # non-trivial factor pair, if recovered
    reason: str                # why factor extraction failed (or "ok")


def check_base(a: int, n: int):
    """Return (gcd, shortcut). If gcd(a, N) > 1 the factor is found classically and no quantum step is needed."""
    g = math.gcd(a, n)
    return g, (1 < g < n)


def order_from_phase(measured: int, n_count: int, n: int) -> tuple[float, int]:
    """Phase m / 2^t and the denominator of its best continued-fraction approximation with denominator <= N."""
    phase = measured / 2 ** n_count
    return phase, Fraction(phase).limit_denominator(n).denominator


def factors_from_order(a: int, r: int, n: int):
    """Shor's classical step. Returns ((p, q), "ok") or (None, reason)."""
    if pow(a, r, n) != 1:
        return None, "order_invalid"
    # Odd orders give no square root of 1 to split N with.
    if r % 2:
        return None, "order_odd"
    y = pow(a, r // 2, n)
    # a^(r/2) = -1 mod N only yields the trivial factors 1 and N.
    if y == n - 1:
        return None, "trivial_root"
    p, q = math.gcd(y - 1, n), math.gcd(y + 1, n)
    for f in (p, q):
        if 1 < f < n:
            return (min(f, n // f), max(f, n // f)), "ok"
    return None, "trivial_factors"


def postprocess(measured: int, n_count: int, a: int, n: int, true_order: int | None = None) -> ShotOutcome:
    """Turn one measurement into an order candidate and, if possible, a factor pair."""
    true_order = true_order or multiplicative_order(a, n)
    phase, r = order_from_phase(measured, n_count, n)
    facs, why = factors_from_order(a, r, n)
    return ShotOutcome(measured, phase, r, pow(a, r, n) == 1, r == true_order, facs, why)


def summarize_counts(counts: dict, n_count: int, a: int, n: int) -> dict:
    """Aggregate per-shot outcomes. Counts keys are phase-register bitstrings (Qiskit order)."""
    true_r = multiplicative_order(a, n)
    tot = sum(counts.values())
    order_ok = fac_ok = 0
    by_reason: dict[str, int] = {}
    for bits, c in counts.items():
        o = postprocess(int(bits, 2), n_count, a, n, true_r)
        order_ok += c * o.order_correct
        fac_ok += c * (o.factors is not None)
        by_reason[o.reason] = by_reason.get(o.reason, 0) + c
    return {"shots": tot, "true_order": true_r, "order_recovered": order_ok, "factored": fac_ok,
            "order_rate": order_ok / tot, "factor_rate": fac_ok / tot, "reasons": by_reason}


def ideal_phase_distribution(a: int, n: int, n_count: int) -> dict:
    """Exact QPE outcome probabilities for order finding (uniform mixture over eigenphases s/r)."""
    r = multiplicative_order(a, n)
    big = 2 ** n_count
    probs = np.zeros(big)
    for s in range(r):
        phi = s / r
        j, k = np.meshgrid(np.arange(big), np.arange(big))
        # Standard QPE amplitude for eigenphase phi; the r eigenvectors are mixed with equal weight.
        amp = np.exp(2j * np.pi * j * (phi - k / big)).sum(axis=1) / big
        probs += np.abs(amp) ** 2 / r
    return {format(k, f"0{n_count}b"): float(p) for k, p in enumerate(probs) if p > 1e-12}


# ---------------------------------------------------------------- circuits
def _compiled_mult_15(a: int, power: int) -> QuantumCircuit:
    """Compiled/specialized: multiply the 4-qubit work register by a^power mod 15 (valid only for N = 15).

    Correct only on residues 1..14: for a in {7, 11, 13} the final X layer swaps |0> and |15>.
    That is harmless here because the work register starts at |1> and never leaves its orbit,
    but it shows how the compiled circuit relies on knowing which states can occur.
    """
    if a not in COMPILED_BASES_15:
        raise ValueError(f"compiled N=15 circuit supports a in {COMPILED_BASES_15}")
    u = QuantumCircuit(4)
    for _ in range(power):
        if a in (2, 13):
            u.swap(2, 3); u.swap(1, 2); u.swap(0, 1)
        if a in (7, 8):
            u.swap(0, 1); u.swap(1, 2); u.swap(2, 3)
        if a in (4, 11):
            u.swap(1, 3); u.swap(0, 2)
        if a in (7, 11, 13):
            u.x(range(4))
    return u


def _generic_mult(a: int, n: int, n_work: int) -> QuantumCircuit:
    """Generic: exact permutation |x> -> |a x mod N> for x < N, identity for x >= N."""
    dim = 2 ** n_work
    perm = np.zeros((dim, dim))
    for x in range(dim):
        perm[(a * x) % n if x < n else x, x] = 1
    u = QuantumCircuit(n_work)
    u.append(UnitaryGate(perm, label=f"x{a}mod{n}"), range(n_work))
    return u


def order_finding_circuit(a: int, n: int, n_count: int | None = None, construction: str = "compiled") -> QuantumCircuit:
    """QPE order-finding circuit: counting register in |+>, work register |1>, controlled a^(2^j) mod N, inverse QFT."""
    g, shortcut = check_base(a, n)
    if shortcut or g != 1:
        raise ValueError(f"gcd({a},{n})={g}: no quantum order finding needed or possible")
    n_work = n.bit_length()
    n_count = n_count or 2 * n_work
    cnt, work = QuantumRegister(n_count, "c"), QuantumRegister(n_work, "w")
    out = ClassicalRegister(n_count, "m")
    qc = QuantumCircuit(cnt, work, out, name=f"shor_{construction}_N{n}_a{a}")
    qc.h(cnt)
    # The work register starts in |1>, a superposition of the eigenvectors of multiplication by a.
    qc.x(work[0])
    for j in range(n_count):
        power = 2 ** j
        if construction == "compiled":
            if n != 15:
                raise ValueError("compiled construction exists only for N = 15")
            # Compiled shortcut: a^4 = 1 mod 15 for every supported a, so powers that are multiples
            # of 4 are the identity and are omitted. This uses knowledge an attacker would not have.
            if power % 4 == 0:
                continue
            u = _compiled_mult_15(a, power % 4)
        elif construction == "generic":
            u = _generic_mult(pow(a, power, n), n, n_work)
        else:
            raise ValueError(construction)
        qc.append(u.to_gate(label=f"{a}^{power}").control(1), [cnt[j], *work])
    # Inverse QFT maps the phase kickback onto the counting register.
    qc.append(QFTGate(n_count).inverse(), cnt)
    qc.measure(cnt, out)
    return qc
