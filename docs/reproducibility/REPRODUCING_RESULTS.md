# Reproducing results

All commands run from the repository root in a VS Code terminal. Python 3.14.3 on Windows 11 was used; any
Python >= 3.10 with the listed packages should work. No IBM Quantum account is needed for anything below.

## Environment

```
python -m pip install -r requirements.txt
python -m pytest -q          # expected: 300 passed
```

Recorded environment for the 2026-12-07 run: Windows-11-10.0.26300, Intel64 Family 6 Model 158 (GenuineIntel),
Python 3.14.3, cryptography 50.0.0, pqcrypto 1.0.0, kyber-py 1.2.0, dilithium-py 1.4.0, slh-dsa 0.2.5.
Starting commit `cfcaff8`.

## PQC layer

| Step | Command | Output | Time |
|---|---|---|---|
| Interoperability and negative paths | `python scripts/security/run_pqc_conformance.py` | `results/layer2/pqc_conformance.json` | ~30 s |
| Microbenchmark statistics (no new timing) | `python scripts/security/analyze_pqc_backends.py` | `results/pqc/backend_*.csv` | seconds |
| Raw microbenchmarks (re-measure) | `python scripts/security/run_pqc_backend_benchmarks.py` | `results/layer2/pqcrypto_*.csv` | ~10 min (SLH-DSA reference dominates) |
| Banking, payload-size, failure experiments | `python scripts/security/run_pqc_banking_experiments.py` | `results/pqc/banking_*.csv`, `security_failures.csv` | ~3-6 min |

Re-measuring overwrites the files listed; archive them first if you want to keep the originals.
Expect absolute milliseconds to differ on other machines and even on the same machine on other days
(see `results/pqc/machine_state_spotcheck.json`). Compare ratios between configurations within one run.
Close other heavy programs and keep the laptop on mains power.

## Other layers (unchanged in this run)

- BB84: `python scripts/security/run_bb84_final.py`, `python scripts/security/run_bb84_qiskit_benchmarks.py`
- Layer 1 paired experiment: `scripts/research/lsd_00_verify_protocol.py` .. `lsd_03_incremental_value.py`
- IBM hardware: **do not re-run** (limited, account-bound jobs). Existing evidence lives in `results/ibm_quantum/`.
- Report: `python scripts/final/check_latex.py` then compile `report/university/main.tex` with pdfLaTeX twice.
