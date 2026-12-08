"""Layer 3: Shor post-processing and circuits, Grover oracle/diffusion and helpers."""
import math

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from src.quantum_attacks import circuit_tools as T
from src.quantum_attacks import grover as G
from src.quantum_attacks import shor as S


# ---------------------------------------------------------------- Shor: classical parts
@pytest.mark.parametrize("a,r", [(2, 4), (4, 2), (7, 4), (8, 4), (11, 2), (13, 4), (14, 2)])
def test_multiplicative_order_mod_15(a, r):
    assert S.multiplicative_order(a, 15) == r


def test_order_rejects_non_coprime_base():
    with pytest.raises(ValueError):
        S.multiplicative_order(6, 15)


def test_gcd_shortcut_detects_lucky_base():
    assert S.check_base(6, 15) == (3, True)
    assert S.check_base(2, 15) == (1, False)


def test_factors_from_valid_even_order():
    assert S.factors_from_order(2, 4, 15) == ((3, 5), "ok")
    assert S.factors_from_order(4, 2, 15) == ((3, 5), "ok")


@pytest.mark.parametrize("a,r,reason", [(2, 3, "order_invalid"), (14, 2, "trivial_root")])
def test_factor_extraction_failure_modes(a, r, reason):
    facs, why = S.factors_from_order(a, r, 15)
    assert facs is None and why == reason


def test_odd_order_rejected():
    # 2 has order 3 modulo 7; an odd order cannot yield a^(r/2).
    assert S.factors_from_order(2, 3, 7) == (None, "order_odd")


@pytest.mark.parametrize("m,r", [(64, 4), (192, 4), (128, 2), (0, 1)])
def test_continued_fraction_order_from_phase(m, r):
    assert S.order_from_phase(m, 8, 15)[1] == r


def test_postprocess_marks_correct_and_wrong_orders():
    good = S.postprocess(64, 8, 2, 15)
    bad = S.postprocess(128, 8, 2, 15)
    assert good.order_correct and good.factors == (3, 5)
    assert not bad.order_correct and bad.factors is None


def test_ideal_phase_distribution_n15_is_four_equal_peaks():
    d = S.ideal_phase_distribution(2, 15, 8)
    assert set(d) == {"00000000", "01000000", "10000000", "11000000"}
    assert all(abs(p - 0.25) < 1e-9 for p in d.values())


def test_summarize_counts_matches_theory_on_exact_distribution():
    counts = {"00000000": 1, "01000000": 1, "10000000": 1, "11000000": 1}
    s = S.summarize_counts(counts, 8, 2, 15)
    assert s["factor_rate"] == 0.5 and s["order_rate"] == 0.5


# ---------------------------------------------------------------- Shor: circuits
@pytest.mark.parametrize("construction", ["compiled", "generic"])
def test_order_finding_circuit_ideal_distribution(construction):
    qc = S.order_finding_circuit(7, 15, 8, construction)
    probs = Statevector(qc.remove_final_measurements(inplace=False)).probabilities_dict(qargs=list(range(8)))
    peaks = {k for k, v in probs.items() if v > 1e-6}
    assert peaks == {"00000000", "01000000", "10000000", "11000000"}


def test_generic_and_compiled_multiplication_agree_on_valid_residues():
    # The compiled network is only correct on residues 1..14 (enough, since the work register
    # starts at |1> and stays in that orbit); |0> and |15> may be mapped differently.
    from qiskit.quantum_info import Operator
    for a in S.COMPILED_BASES_15:
        uc, ug = Operator(S._compiled_mult_15(a, 1)).data, Operator(S._generic_mult(a, 15, 4)).data
        for x in range(1, 15):
            assert np.argmax(np.abs(uc[:, x])) == np.argmax(np.abs(ug[:, x])) == (a * x) % 15


def test_compiled_circuit_refuses_other_moduli():
    with pytest.raises(ValueError):
        S.order_finding_circuit(2, 21, construction="compiled")


def test_order_finding_rejects_shared_factor_base():
    with pytest.raises(ValueError):
        S.order_finding_circuit(3, 15)


# ---------------------------------------------------------------- Grover
@pytest.mark.parametrize("n,marked", [(2, "11"), (2, "01"), (3, "000"), (3, "101"), (4, "0110")])
def test_oracle_marks_only_target(n, marked):
    assert G.oracle_marks_only(n, marked)


def test_oracle_rejects_bad_bitstring():
    with pytest.raises(ValueError):
        G.phase_oracle(3, "10")


@pytest.mark.parametrize("n,k", [(2, 1), (3, 2), (4, 3), (5, 4), (6, 6)])
def test_optimal_iterations(n, k):
    assert G.optimal_iterations(n) == k


def test_two_qubit_grover_is_exact():
    sv = Statevector(G.grover_circuit(2, "10", 1, measure=False))
    assert abs(sv.probabilities_dict()["10"] - 1.0) < 1e-9


@pytest.mark.parametrize("n,marked,k", [(3, "011", 1), (3, "011", 2), (3, "011", 3), (4, "1001", 3)])
def test_statevector_success_matches_sin_squared(n, marked, k):
    p = Statevector(G.grover_circuit(n, marked, k, measure=False)).probabilities_dict().get(marked, 0)
    assert abs(p - G.theoretical_success(n, k)) < 1e-9


def test_overshooting_iterations_lowers_success():
    assert G.theoretical_success(3, 3) < G.theoretical_success(3, 2)


def test_success_from_counts_and_queries():
    assert G.success_from_counts({"11": 3, "00": 1}, "11") == 0.75
    assert G.classical_queries(4) == {"N": 16, "classical_worst": 15, "classical_expected": 8.5}


# ---------------------------------------------------------------- helpers
def test_metrics_extracts_two_qubit_counts():
    tq = T.generic_transpile(G.grover_circuit(2, "11", 1))
    m = T.metrics(tq)
    assert m["two_qubit_gates"] == m["ops"].get("cx", 0) and m["two_qubit_gates"] >= 2 and m["depth"] > 0


def test_wilson_interval_contains_estimate():
    lo, hi = T.wilson(50, 100)
    assert lo < 0.5 < hi and math.isclose(lo + hi, 1.0, rel_tol=1e-9)


def test_total_variation_bounds():
    assert T.total_variation({"0": 5}, {"0": 1}) == 0
    assert T.total_variation({"0": 1}, {"1": 1}) == 1


def test_noise_model_none_for_zero():
    assert T.depolarizing_model(0) is None
    assert T.depolarizing_model(0.01) is not None


def test_noisy_simulation_reduces_grover_success():
    tq = T.generic_transpile(G.grover_circuit(4, "1111", 3))
    ideal = G.success_from_counts(T.run_counts(tq, 2000, 3), "1111")
    noisy = G.success_from_counts(T.run_counts(tq, 2000, 3, T.depolarizing_model(0.02)), "1111")
    assert noisy < ideal - 0.2
