# Layer 3 implementation audit (starting state)

Audit date 2026-12-08, starting commit `c9c7c30`, branch `main`. Baseline test suite before any Layer 3 change:
**300 passed, 0 failed, 0 skipped.** Environment: Python 3.14.3, Qiskit 2.5.2, Qiskit Aer 0.17.2,
qiskit-ibm-runtime 0.49.0.

Source of truth: executable code, tests, raw artifacts and reproducibility, not documentation.
Scale: VERIFIED / PARTIALLY VERIFIED / UNVERIFIED / STALE / INCORRECT / NOT REPRODUCIBLE.

## What existed before this run

- **Grover:** a single hard-coded two-qubit circuit (marked |11>, one iteration) in
  `scripts/ibm_quantum/hw_common.py::grover` and `scripts/ibm_quantum/run_bb84_grover_hardware.py::grover_2q`.
  No reusable oracle, no iteration control, no larger search spaces, no tests of its own.
- **Shor:** no code anywhere in the repository (`git grep` finds only prose and citations).
- **Layer 3 package, tests, results directory, notebook:** none.

## Claims

| # | Claim (where) | Status | Evidence |
|---|---|---|---|
| 1 | Two-qubit Grover, marked \|11>: ideal success 1.000 (README, LAYER2_FINAL_RESULTS, report tables) | VERIFIED | Aer ideal counts in `results/ibm_quantum/` and re-simulated in this run (L3-E6) |
| 2 | Noisy Aer success 0.9678 | VERIFIED | `results/ibm_quantum/hardware_backend_table.csv` (0.96783); per-opt-level 0.9673-0.9680 in `hardware_grover_summary.csv` |
| 3 | IBM hardware success 0.9460 (pooled) | VERIFIED | `results/ibm_quantum/backend_runs/A/job_0[1-5]_*.json`: backend `ibm_marrakesh`, physical qubits [135, 139] (CZ pair), 2048 shots, transpiler seed 20261008, optimization levels 0-3, submitted 2026-10-07 06:44-06:5x UTC, job IDs db2ugk42ljfc73d57mi0, db2ukr42ljfc73d57ttg, db2ul8u8v0ts73c3j3i0, db2ulj7r11fs7397go30, db2ulu42ljfc73d57vl0; raw counts per circuit present (e.g. job 1, opt 1: 1965/2048 = 0.9595). Pooled mean of the four opt-level means = 0.9460 |
| 4 | Pilot hardware Grover 958/1024 = 0.9355 (`IBM_HARDWARE_RESULTS.md`, failure 0.0645) | VERIFIED | `results/ibm_quantum/bb84_grover_experiments.json`, job db2u94vr11fs7397g1u0, qubits [0, 1] |
| 5 | Grover hardware result says nothing about AES (report limitations) | VERIFIED (correct framing) | |
| 6 | "Shor's algorithm is not implemented" (README, IBM_HARDWARE_RESULTS, report limitations, LAYER2_FINAL_RESULTS) | VERIFIED at start; **STALE after this run** | no Shor code existed at `c9c7c30`; now `src/quantum_attacks/shor.py`. Historical reports left unchanged; README updated |
| 7 | "Layer 3 (attack simulation) is not implemented / future work" (README, traceability FR8, Minor Project Report) | VERIFIED at start for quantum attacks; **PARTIALLY STALE after this run** | Shor and Grover analysis now exist; MITM, brute-force and adversarial-ML attacks remain unimplemented |
| 8 | Progress report schedule row "Quantum Attack Simulation (Shor's & Grover's Algorithm)", days 45-52 | Not a completion claim | user's uncommitted DOCX, read only, not modified |
| 9 | Any claim that Shor or Grover was "completed" before this run | UNVERIFIED / not found | no such statement located in tracked files or the two report DOCX files |

## Decision

Historical Grover hardware artifacts are verified and stay immutable. Layer 3 is built as a new package
`src/quantum_attacks/` that reuses nothing from the scripts except the historical circuit, which is copied
into the reproduction experiment and checked to give the same state as the new generic oracle.
