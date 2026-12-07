# Claim-evidence matrix

Each headline claim, the artifact that supports it and the script that regenerates it. Status uses the audit scale
(see `docs/audits/PQC_IMPLEMENTATION_AUDIT.md`). Non-PQC rows were carried over from existing documents and were not
re-run in the 2026-12-07 session.

| Claim | Evidence | Regenerate | Status |
|---|---|---|---|
| Local-sum observable improves a matched QNN (mean PR-AUC +0.054, 95% CI [0.015, 0.091], 20 seeds) | `results/layer1/local_sum_decisive/` | `scripts/research/lsd_01..03` | VERIFIED earlier; unchanged |
| No verified incremental quantum value over XGBoost + matched classical control | `results/layer1/local_sum_decisive/` | `scripts/research/lsd_03_incremental_value.py` | VERIFIED earlier; unchanged |
| Reference and compiled PQC backends interoperate for all 8 parameter sets | `results/layer2/pqc_conformance.json` (65/65) | `run_pqc_conformance.py` | VERIFIED 2026-12-07 |
| Key/ciphertext/signature sizes match FIPS 203/204 | `tests/test_pqc_envelope.py` | `pytest` | VERIFIED |
| Compiled backend 3.4x-61.8x faster per operation | `results/pqc/backend_speedup.csv` | `analyze_pqc_backends.py` | VERIFIED (SLH-DSA reference n = 3) |
| End to end, compiled PQC ~28x classical; reference ~10x compiled; hybrid ~1.04x PQC | `results/pqc/banking_summary.csv` | `run_pqc_banking_experiments.py` | VERIFIED (ratios; absolute ms machine-dependent) |
| PQC adds ~4.4 KB/message: 15.1x (314 B), 2.08x (4 KB), 1.07x (64 KB) | `results/pqc/banking_summary.csv` | same | VERIFIED |
| Tamper, wrong-key and replay attempts are rejected at the expected stage | `results/pqc/security_failures.csv` (45/45) | same | VERIFIED |
| Hybrid session key depends on both ECDH and ML-KEM secrets | `tests/test_pqc_envelope.py::test_hybrid_key_depends_on_mlkem_secret` | `pytest` | VERIFIED |
| SLH-DSA-128s reference signing ~15 s | `results/layer2/signature_benchmarks.csv` | - | NOT REPRODUCIBLE (controlled run: 4.33 s) |
| BB84 simulators agree (MAE 0.0028) and detect intercept-resend | `results/layer2/bb84_*` | `run_bb84_final.py` | VERIFIED earlier; unchanged |
| Selected circuits ran on IBM hardware (5 jobs, `ibm_marrakesh`) | `results/ibm_quantum/` | not re-run | VERIFIED earlier; immutable |
| No liboqs measurements exist | `results/layer2/pqc_benchmark_meta.json` | - | VERIFIED |
