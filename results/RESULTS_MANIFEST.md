# Results manifest

Every result directory, what produced it and whether it is authoritative. Files are never overwritten silently:
superseded runs are archived next to the new ones. Note `*.csv` is git-ignored globally; tracked result CSVs are
added with `git add -f`.

| Path | Produced by | Status |
|---|---|---|
| `results/pqc/backend_summary.csv`, `backend_speedup.csv` | `scripts/security/analyze_pqc_backends.py` (re-analysis of `results/layer2/pqcrypto_raw.csv`) | **Authoritative** PQC microbenchmark statistics (bootstrap CIs) |
| `results/pqc/banking_raw.csv`, `banking_summary.csv`, `banking_meta.json` | `scripts/security/run_pqc_banking_experiments.py` (interleaved run, 2026-12-07) | **Authoritative** end-to-end, payload-size and throughput results |
| `results/pqc/security_failures.csv` | same script | **Authoritative** tamper / wrong-key / replay results |
| `results/pqc/machine_state_spotcheck.json` | manual spot check, recorded values | Explains absolute-latency shift between dates |
| `results/pqc/archive_sequential_run/` | first, sequential version of the banking script | Archived: shows machine-state drift; not used for conclusions |
| `results/layer2/pqc_conformance.json` | `scripts/security/run_pqc_conformance.py` | **Authoritative** interoperability and negative-path checks |
| `results/layer2/pqcrypto_raw.csv` | `scripts/security/run_pqc_backend_benchmarks.py` (2026-10-07) | **Authoritative raw** microbenchmark rows |
| `results/layer2/pqcrypto_summary.csv`, `pqc_backend_comparison.csv`, `pqc_benchmark_meta.json` | same | Historical summaries (t-interval CIs); superseded for statistics by `results/pqc/` |
| `results/layer2/end_to_end_banking_*.csv` | `scripts/security/run_end_to_end_banking.py` (2026-10-07) | Historical end-to-end run; ratios agree with the new run |
| `results/layer2/signature_benchmarks.csv`, `pqc_kem_benchmarks.csv`, `classical_crypto_benchmarks.csv`, `hybrid_crypto_benchmarks.csv`, `end_to_end_benchmarks.csv` | `scripts/security/run_layer2_benchmarks.py` (earliest session) | Historical; contains the non-reproduced ~15.2 s SLH-DSA figure |
| `results/layer2/bb84_*` | `scripts/security/run_bb84_final.py`, `run_bb84_qiskit_benchmarks.py` | **Authoritative** BB84 simulation results (unchanged) |
| `results/ibm_quantum/` | `scripts/run_ibm_hardware.py` and analysis scripts | **Authoritative, immutable** IBM hardware evidence (5 jobs, `ibm_marrakesh`) |
| `results/layer1/` | Layer 1 research scripts (`scripts/research/`) | **Authoritative** Layer 1 results (unchanged) |
| `results/integration/` | `scripts/integration/` | **Authoritative** Layer 1 -> Layer 2 routing experiment (unchanged) |
| `results/final/final_results.json` | `scripts/final/` | Consolidated numbers for the LaTeX report (October state; not regenerated in this run) |
| `results/layer3/raw/` | `scripts/layer3/run_shor_experiments.py`, `run_grover_experiments.py` (2026-12-08) | **Authoritative** Layer 3 raw counts with provenance |
| `results/layer3/processed/` | same | **Authoritative** Layer 3 summaries (Wilson CIs, TVD) |
| `results/layer3/tables/` | `scripts/layer3/build_layer3_tables.py` | Literature estimates (labelled), toy-vs-literature gap, threat matrix |
| `results/layer3/figures/` | `scripts/layer3/make_layer3_figures.py` | Figures, each drawn from the CSVs above |
