"""Build Layer 3 tables: literature resource estimates (L3-E12), toy-vs-literature gap, quantum threat matrix (L3-E13).

Literature numbers are typed in from docs/research/layer3/REFERENCE_PAPER_IMPLEMENTATION_MAP.md and every row
carries `source_type = literature`. QSFD measurements are read from results/layer3/processed/ and carry
`source_type = QSFD measurement`. The two are never mixed without that label.

Usage: python scripts/layer3/build_layer3_tables.py   (after run_shor_experiments.py and run_grover_experiments.py)
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_common import PROC, ROOT, write_csv  # noqa: E402

TABLES = ROOT / "results" / "layer3" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

LITERATURE = [
    # target, quantity, value, unit, reference, note
    ("RSA-2048", "physical qubits", 20e6, "qubits", "Gidney & Ekera 2021", "surface code, gate error 1e-3, 1 us cycle"),
    ("RSA-2048", "expected runtime", 8, "hours", "Gidney & Ekera 2021", "same assumptions"),
    ("RSA-2048", "abstract logical qubits", 3 * 2048 + 0.002 * 2048 * math.log2(2048), "logical qubits", "Gidney & Ekera 2021", "3n + 0.002 n lg n"),
    ("RSA-2048", "Toffoli + T/2 count", 2.7e9, "gates", "Gidney & Ekera 2021 Table 1", ""),
    ("RSA-3072", "Toffoli + T/2 count", 9.9e9, "gates", "Gidney & Ekera 2021 Table 1", ""),
    ("RSA-3072", "logical qubits", 6146, "logical qubits", "Roetteler et al. 2017", "Haner et al. 2n+2 construction"),
    ("ECC P-256", "logical qubits", 2330, "logical qubits", "Roetteler et al. 2017", "point addition simulated in LIQUi|>"),
    ("ECC P-256", "Toffoli count", 130e9, "gates", "Roetteler et al. 2017 via Gidney & Ekera 2021 Table 1", "448 n^3 lg n + 4090 n^3 at n = 256"),
    ("ECC 160-bit", "logical qubits", 1000, "logical qubits", "Proos & Zalka 2003", "vs ~2000 for RSA-1024"),
    ("AES-256", "Grover G-cost x depth (NIST original)", 2.0 ** 298, "gate x depth", "NIST via Mandal et al. 2024", "security category 5 threshold"),
    ("AES-256", "Grover G-cost x depth (revised)", 2.0 ** 285, "gate x depth", "Jaques et al. via Mandal et al. 2024", ""),
    ("AES-256", "idealized Grover oracle queries", 2.0 ** 128, "queries", "Grover 1996 (generic bound)", "~(pi/4) 2^128; ignores oracle cost"),
    ("AEGIS-128", "one Grover oracle: CNOT count", 5163968, "gates", "Mandal et al. 2024 Table 12", "width 6496 qubits"),
]


def main():
    lit = [{"source_type": "literature", "target": t, "quantity": q, "value": v, "log10_value": math.log10(v),
            "unit": u, "reference": r, "note": n} for t, q, v, u, r, n in LITERATURE]
    write_csv(TABLES / "literature_resource_estimates.csv", lit)

    # Toy-vs-literature gap: QSFD's measured N = 15 circuits against cryptographic targets.
    with open(PROC / "shor_resources.csv", encoding="utf-8") as f:
        res = [r for r in csv.DictReader(f) if r["target"] == "all_to_all"]
    gap = []
    for r in res:
        gap.append({"source_type": "QSFD measurement", "item": f"Shor {r['construction']} N={r['N']}",
                    "logical_qubits": int(r["logical_qubits"]), "two_qubit_gates": int(r["two_qubit_gates"]),
                    "bits_factored": int(r["N"]).bit_length()})
    gap += [
        {"source_type": "literature", "item": "RSA-2048 (Gidney & Ekera 2021)", "logical_qubits": 6166,
         "two_qubit_gates": 2.7e9, "bits_factored": 2048},
        {"source_type": "literature", "item": "RSA-3072 (Roetteler et al. 2017 / Gidney & Ekera 2021)", "logical_qubits": 6146,
         "two_qubit_gates": 9.9e9, "bits_factored": 3072},
        {"source_type": "literature", "item": "ECC P-256 (Roetteler et al. 2017)", "logical_qubits": 2330,
         "two_qubit_gates": 130e9, "bits_factored": 256},
    ]
    write_csv(TABLES / "toy_vs_literature_resources.csv", gap)

    threat = [
        {"layer2_primitive": "RSA-3072 (signatures/key transport baseline)", "quantum_threat": "Shor: integer factoring",
         "layer3_evidence": "L3-E1..E4 toy order finding (N = 15, 21) + Gidney-Ekera / Roetteler et al. estimates",
         "current_practical_attack": "No: needs thousands of logical qubits and billions of Toffolis on a fault-tolerant machine",
         "qsfd_response": "Migrate signatures and key establishment to ML-DSA / ML-KEM (Layer 2)"},
        {"layer2_primitive": "ECC P-256 (ECDH, ECDSA)", "quantum_threat": "Shor: elliptic-curve discrete logarithm",
         "layer3_evidence": "Literature only (Proos-Zalka; Roetteler et al.): ~2330 logical qubits, fewer than RSA-3072",
         "current_practical_attack": "No", "qsfd_response": "ML-KEM-768 / ML-DSA-65, or hybrid during migration (Layer 2 config D)"},
        {"layer2_primitive": "AES-256-GCM", "quantum_threat": "Grover: generic key search",
         "layer3_evidence": "L3-E6..E11 toy Grover (N <= 64) + NIST / Mandal et al. cost thresholds (2^285-2^298 gate x depth)",
         "current_practical_attack": "No", "qsfd_response": "Keep 256-bit keys; idealized Grover leaves ~2^128 queries"},
        {"layer2_primitive": "ML-KEM-768", "quantum_threat": "No known Shor-type attack; generic Grover-type speedups only",
         "layer3_evidence": "Not tested in Layer 3 (outside scope); rests on lattice cryptanalysis literature and FIPS 203",
         "current_practical_attack": "None known", "qsfd_response": "Primary KEM"},
        {"layer2_primitive": "ML-DSA-65", "quantum_threat": "No known Shor-type attack; generic speedups only",
         "layer3_evidence": "Not tested in Layer 3; FIPS 204", "current_practical_attack": "None known", "qsfd_response": "Primary signature"},
        {"layer2_primitive": "SLH-DSA-SHA2-128s", "quantum_threat": "Hash-based: generic quantum search lowers hash security margins",
         "layer3_evidence": "Not tested in Layer 3; FIPS 205 parameter choice already accounts for generic quantum search",
         "current_practical_attack": "None known", "qsfd_response": "Conservative backup signature"},
    ]
    write_csv(TABLES / "quantum_threat_matrix.csv", threat)
    print("wrote", TABLES)


if __name__ == "__main__":
    main()
