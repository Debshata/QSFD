# PQC implementation audit

Audit date 2026-12-07, starting commit `cfcaff8`, branch `main`. Baseline test suite: **269 passed** before any change.

Classification: VERIFIED (re-checked by running code in this audit) / PARTIALLY VERIFIED / STALE (was true for an earlier
state, no longer matches the evidence) / UNVERIFIED / INCORRECT / NOT REPRODUCIBLE.

## Starting question

Existing documents say the PQC layer is implemented and benchmarked, while the task brief treated it as unfinished. The
evidence settles this: the primitives, both backends and microbenchmarks **were** implemented and working. What was missing
was conformance evidence beyond self-consistency, a reusable integration module with stage-labelled rejection, payload-size
and throughput results, a security-failure experiment, replay protection, bootstrap CIs and a documented hybrid KDF.

## Claim-by-claim

| # | Claim (source) | Status | Evidence / note |
|---|---|---|---|
| 1 | ML-KEM-512/768/1024, ML-DSA-44/65/87, SLH-DSA-SHA2-128s/128f are implemented (README, LAYER2 docs) | VERIFIED | `src/security/pqc/backends.py`; round trips in `tests/test_pqc_backends.py` |
| 2 | Two backends: pure-Python reference and compiled pqcrypto | VERIFIED | `detect_backends()`; versions in `results/layer2/pqc_benchmark_meta.json` |
| 3 | Backends implement the FIPS standards | PARTIALLY VERIFIED | Cross-backend interoperability 65/65 (`results/layer2/pqc_conformance.json`); FIPS sizes asserted. No ACVP/KAT vectors |
| 4 | Native liboqs not available; no liboqs measurements | VERIFIED | wrapper import fails to load a native library; nothing in results claims liboqs |
| 5 | Speedups 3.4x-61.8x (README RQ4) | VERIFIED | Re-analysed from raw rows: `results/pqc/backend_speedup.csv`, now with bootstrap CIs |
| 6 | ML-KEM-768 speedups 51x / 57x / 61x; ML-DSA-65 sign 4.8x, verify 58x | VERIFIED | same file |
| 7 | SLH-DSA-128s sign reference 4.33 s vs pqcrypto 1.27 s, 3.4x | VERIFIED (n = 3 reference) | flagged `small_n_warning` |
| 8 | SLH-DSA-128s reference signing "~15 seconds per signature" (README section on PQC cost) | NOT REPRODUCIBLE | earlier session, n = 5, preserved as history; controlled run gives 4.33 s |
| 9 | "ML-DSA ... high variance (86-1494 ms across 30 runs)" (README) | STALE | current raw data: reference ML-DSA-65 sign min 24.7, max 143 ms, n = 30. Text corrected |
| 10 | ML-DSA-65 signature ~47x ECDSA, SLH-DSA ~112x | VERIFIED | 3309 / ~71 B; 7856 / ~71 B |
| 11 | End-to-end medians classical 0.30 ms, compiled PQC 10.15 ms, reference 72.8 ms, hybrid 10.5 ms (LAYER2_FINAL_RESULTS) | PARTIALLY VERIFIED | Ratios reproduce (B/A 28x vs 34x; ref/opt 9.9x vs 7.2x; hybrid/PQC 1.04 vs 1.04). Absolute times do not: the machine ran ~2.9x slower on 2026-12-07 (`results/pqc/machine_state_spotcheck.json`) |
| 12 | Hybrid mode combines ECDH and ML-KEM via HKDF | VERIFIED | now documented: concatenation combiner, `src/security/integration/pqc_envelope.py`; test shows key depends on ML-KEM secret |
| 13 | Tampering is detected | VERIFIED (new) | 45/45 cases rejected at the expected stage, `results/pqc/security_failures.csv` |
| 14 | Replay is prevented | INCORRECT before this audit, VERIFIED after | old workflow had no replay check; new envelope rejects reused transaction ids |
| 15 | Payload expansion 15.18x | VERIFIED, now with denominator | denominator is plaintext bytes; small/medium/large table in `PQC_FINAL_RESULTS.md` |
| 16 | 95% CIs reported | PARTIALLY VERIFIED | old summaries used t-intervals on the mean; new results add bootstrap CIs of the median |
| 17 | Qiskit is not used for PQC | VERIFIED | no Qiskit import under `src/security/pqc` or the PQC scripts |

## Code-level findings

- `Kem.decaps` had an identical expression on both sides of a conditional; harmless, left as is to avoid touching validated code.
- Reference SLH-DSA keys are library objects rather than bytes; the conformance script converts them with `.digest()` / `PublicKey.from_digest`.
- `Signer.verify` for pqcrypto catches `ValueError` (pqcrypto's `InvalidSignatureError` subclasses it): verified by negative tests.

## Not changed

Validated Layer 1 results, BB84 results and IBM hardware artifacts were not modified. The October end-to-end CSVs in
`results/layer2/` are kept unchanged; new results live in `results/pqc/`.
