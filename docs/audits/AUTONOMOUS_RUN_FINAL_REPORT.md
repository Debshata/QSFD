# Autonomous run: final report (2026-12-07)

Branch `main`, starting commit `cfcaff8`. Work done in Python only (Qiskit untouched; it is not used for PQC).

## Outcome

- **Tests:** 269 passed at start, **300 passed** at end (31 new tests in `tests/test_pqc_envelope.py`).
- **PQC status settled by evidence:** primitives, both backends and microbenchmarks already worked. Added: cross-backend
  conformance checks, a reusable envelope with replay protection and stage-labelled rejection, payload-size, throughput
  and failure experiments, bootstrap CIs, a documented hybrid KDF and corrected claims.
- **Algorithms:** ML-KEM-512/768/1024 (primary 768), ML-DSA-44/65/87 (primary 65), SLH-DSA-SHA2-128s/128f; classical
  ECDH/ECDSA P-256, RSA-3072, AES-256-GCM.
- **Backends:** `reference_python` (kyber-py 1.2.0, dilithium-py 1.4.0, slh-dsa 0.2.5) and `pqcrypto` 1.0.0. liboqs native
  library unavailable (import fails building it): no liboqs numbers.

## Observation counts

- Conformance: 65 checks, 0 failures.
- Microbenchmarks (existing raw rows, re-analysed): 6,982 timed operations across 63 backend x algorithm x operation cells.
- Banking experiment: 3 payloads x (200 for A, B, D + 100 for C) = 2,100 timed transactions, plus 5 warm-ups per cell.
- Security failures: 45 cases.

## Main result

In a fixed banking-transaction workflow, compiled ML-KEM-768 + ML-DSA-65 costs ~28x the classical ECDH + ECDSA time
(31.6 vs 1.12 ms median today), the pure-Python reference costs ~10x the compiled backend, and a hybrid costs 1.04x PQC
alone. ML-DSA signing is ~95% of PQC latency. PQC adds a fixed ~4.4 KB per message. Per operation, the compiled backend
is 3.4x-61.8x faster; the gain is ~50-60x for lattice keygen/encaps/decaps/verify but only ~4-5x for ML-DSA signing.

## Things that went wrong and how they were handled

- The first banking run executed configurations sequentially and showed drift (the hybrid block ran even its ECDH part
  3-4x slower). The run was redesigned to interleave configurations; the first run is archived, not deleted.
- Absolute times today are ~2.9x those measured on 2026-10-07 for identical primitives (spot check recorded). Ratios
  agree with October; absolute numbers are reported as machine-state dependent.

## Files

New authoritative: `docs/research/layer2/PQC_FINAL_RESULTS.md`, `docs/audits/PQC_IMPLEMENTATION_AUDIT.md`,
`docs/research/pqc/REFERENCE_PAPER_IMPLEMENTATION_MAP.md`, `docs/audits/REPOSITORY_STRUCTURE_AUDIT.md`,
`docs/RESEARCH_INDEX.md`, `docs/reproducibility/REPRODUCING_RESULTS.md`, `docs/research/CLAIM_EVIDENCE_MATRIX.md`,
`results/RESULTS_MANIFEST.md`, `results/pqc/*`, `results/layer2/pqc_conformance.json`, `CITATION.cff`, `pyproject.toml`.
Code: `src/security/integration/pqc_envelope.py`, `src/security/benchmarking/stats.py`,
`scripts/security/run_pqc_conformance.py`, `scripts/security/run_pqc_banking_experiments.py`,
`scripts/security/analyze_pqc_backends.py`. `requirements.txt` gained the missing `pqcrypto` dependency.

## Deliberately not done

- No wholesale move to `src/qsfd/`: judged too risky unattended (see the structure audit); recommended layout recorded.
- No directories merged or deleted.
- No changes to Layer 1, BB84, IBM hardware artifacts, the LaTeX report or `results/final/final_results.json`
  (the report still quotes October end-to-end numbers, whose ratios match).
- No NIST/ACVP KATs (not available offline). No IBM jobs run.
- Secret scan of tracked files: no tokens, private keys or API keys found.

## Limitations

Single Windows desktop; wall-clock timing in CPython; no network; SLH-DSA reference n = 3; conformance is interoperability,
not KAT; hybrid combiner is a simple concatenation, not a standardized construction; nothing is production cryptography.
