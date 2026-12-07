# PQC layer: final results

**Label: research/reference implementation, not production cryptography.**

## 1. Research question

What computational, communication and integration overhead arises when standardized post-quantum
cryptographic mechanisms are introduced into a banking-transaction security workflow, and how strongly do
the measured costs depend on implementation backend?

## 2. Algorithms and parameter sets

| Role | Primary | Also measured | Standard |
|---|---|---|---|
| KEM | ML-KEM-768 | ML-KEM-512, ML-KEM-1024 | FIPS 203 |
| Signature | ML-DSA-65 | ML-DSA-44, ML-DSA-87 | FIPS 204 |
| Hash-based signature | SLH-DSA-SHA2-128s | SLH-DSA-SHA2-128f | FIPS 205 (pure mode, empty context) |
| Classical baseline | ECDH P-256, ECDSA P-256, RSA-3072, AES-256-GCM | | `cryptography` 50.0.0 (OpenSSL) |

## 3. Backends

| Name | What it is | Versions |
|---|---|---|
| `reference_python` | Pure-Python educational implementations | kyber-py 1.2.0, dilithium-py 1.4.0, slh-dsa 0.2.5 |
| `pqcrypto` | Python bindings to compiled PQClean C code | pqcrypto 1.0.0 |
| liboqs | Python wrapper (liboqs-python 0.16.0.1) installed, **native library build failed** (no CMake/MSVC) | **no measurements; not claimed** |

Interface: `src/security/pqc/backends.py` (`Kem`, `Signer`; backend is always named explicitly, nothing is substituted silently).

## 4. Correctness and conformance

`scripts/security/run_pqc_conformance.py` -> `results/layer2/pqc_conformance.json`: **65 checks, 0 failures.**

- **Interoperability (conformance evidence).** For all three ML-KEM sets: reference keygen -> pqcrypto encaps -> reference
  decaps and the reverse give identical shared secrets (5/5 each). For all three ML-DSA sets: signatures cross-verify in both
  directions (5/5 each). For both SLH-DSA sets: cross-verification in both directions (1/1 each; the reference signer is slow).
  Two independently written codebases agreeing byte-for-byte is strong evidence that both follow FIPS 203/204/205 encodings.
- **Sizes** match the FIPS tables (asserted in `tests/test_pqc_envelope.py`).
- **Negative paths.** Tampered ML-KEM ciphertexts yield a different secret (implicit rejection, no exception), wrong secret
  keys yield a different secret, truncated ciphertexts raise; modified messages, modified/truncated signatures and wrong
  public keys are rejected.
- **Not done:** official NIST/ACVP known-answer tests (vectors not available offline). Self-consistency and interoperability
  are reported separately from standards conformance and do not replace KATs.

## 5. Microbenchmarks (reference vs. optimized)

Source: existing raw timings `results/layer2/pqcrypto_raw.csv` (measured 2026-10-07, warm-ups excluded, `time.perf_counter_ns`),
re-analysed by `scripts/security/analyze_pqc_backends.py` -> `results/pqc/backend_summary.csv`, `results/pqc/backend_speedup.csv`.
Speedup = reference median / optimized median; 95% CI by independent bootstrap of each sample.

| Algorithm | Operation | n ref / opt | Ref median (ms) | Opt median (ms) | Speedup [95% CI] |
|---|---|---|---|---|---|
| ML-KEM-768 | keygen | 30 / 200 | 3.71 | 0.072 | 51.5 [51.1, 52.9] |
| ML-KEM-768 | encaps | 30 / 200 | 5.02 | 0.088 | 57.3 [56.6, 58.2] |
| ML-KEM-768 | decaps | 30 / 200 | 6.78 | 0.111 | 61.0 [60.4, 61.7] |
| ML-DSA-65 | keygen | 30 / 200 | 11.50 | 0.237 | 48.5 [48.3, 48.9] |
| ML-DSA-65 | sign | 30 / 200 | 45.49 | 9.455 | 4.8 [3.6, 7.1] |
| ML-DSA-65 | verify | 30 / 200 | 12.65 | 0.220 | 57.6 [57.2, 58.0] |
| SLH-DSA-SHA2-128s | sign | **3** / 30 | 4331 | 1269 | 3.4 [3.4, 3.7] (n = 3, indicative only) |
| SLH-DSA-SHA2-128s | verify | 10 / 200 | 4.42 | 1.23 | 3.6 [3.5, 3.7] |

All 27 compared operations: 3.4x to 61.8x. Lattice keygen/encaps/decaps/verify gain ~50-60x; ML-DSA signing gains only ~4-5x
and SLH-DSA ~3-9x. ML-DSA signing has the widest spread (reference SD 36 ms on a 45 ms median), consistent with the
rejection-sampling loop described by Ducas et al. (expected 4-7 iterations).

## 6. End-to-end banking experiment

`scripts/security/run_pqc_banking_experiments.py` (workflow in `src/security/integration/pqc_envelope.py`):
hash -> sign -> key establishment -> HKDF-SHA256 -> AES-256-GCM -> replay check -> decapsulate -> decrypt -> verify,
in memory (no network). Configurations interleaved round-robin. n = 200 (C: 100) per configuration and payload, 5 warm-ups.
Small payload = one 314-byte JSON transaction. Raw rows: `results/pqc/banking_raw.csv`; statistics: `results/pqc/banking_summary.csv`.

| Config | Median ms [95% CI] | P95 ms | Ratio to A | Throughput (tx/s) |
|---|---|---|---|---|
| A classical (ECDH + ECDSA) | 1.12 [1.08, 1.15] | 1.89 | 1.0 | 897 |
| B PQC optimized (ML-KEM-768 + ML-DSA-65, pqcrypto) | 31.6 [30.9, 33.2] | 45.8 | 28 | 32 |
| C PQC reference (same, pure Python) | 313 [267, 360] | 715 | 280 | 3.2 |
| D hybrid (ECDH+ML-KEM-768, ECDSA+ML-DSA-65) | 32.9 [31.8, 33.9] | 44.6 | 29 | 30 |

Stage medians (small payload, ms): signing dominates B (29.9 of 31.6) and D (29.9 of 32.9). ML-KEM encapsulation + HKDF costs
0.38 ms in B vs. 0.34 ms for ephemeral ECDH in A; AES-GCM is < 0.05 ms everywhere. In C, signing is 216 ms, verification 46 ms,
key establishment 17 + 23 ms.

**Backend dependence:** C / B = 9.9x end to end (small payload). **Hybrid cost over PQC-only:** D / B = 1.04.

## 7. Communication overhead and payload size

Expansion = wire bytes / plaintext bytes (wire = nonce + AES-GCM ciphertext and tag + ECDH point + KEM ciphertext + signatures).

| Config | Overhead (B) | Small (314 B) | Medium (4096 B) | Large (65536 B) |
|---|---|---|---|---|
| A classical | 164 | 1.52 | 1.04 | 1.003 |
| B / C PQC | 4425 (1088 KEM ct + 3309 sig + 28 AEAD) | 15.09 | 2.08 | 1.068 |
| D hybrid | 4561 | 15.53 | 2.11 | 1.070 |

The PQC overhead is a fixed ~4.4 KB per message, so it dominates small transactions and becomes negligible for large ones.
Latency barely depends on payload size in this range (B: 31.6 / 31.9 / 34.7 ms), because signing a fixed-size digest dominates.

## 8. Security failure experiment

`results/pqc/security_failures.csv`: **45 / 45 cases rejected at the expected stage** (untampered baselines accepted).
AES-GCM ciphertext/tag/nonce flips and a changed transaction id -> `aead_tag`; ML-KEM ciphertext bit flip -> implicit rejection,
then `aead_tag`; truncated KEM ciphertext or invalid ECDH point -> `key_establishment`; ML-DSA / ECDSA signature flips and a
wrong verification key -> `signature_pq` / `signature_ecdsa`; wrong receiver KEM or ECDH key -> `aead_tag`; replayed envelope ->
`replay`. In the hybrid suite, replacing only the ML-KEM key still fails, showing the session key depends on both secrets.

## 9. Measurement caveats

- **Machine-state drift.** A first, sequential run (archived in `results/pqc/archive_sequential_run/`) showed the hybrid block
  running every stage, including its classical ECDH part, 3-4x slower than the same operations in other blocks: drift, not cost.
  The run was redesigned to interleave configurations. Separately, a spot check (`results/pqc/machine_state_spotcheck.json`)
  found the machine about 2.9x slower on 2026-12-07 than on 2026-10-07 for identical primitives. **Absolute milliseconds are
  machine-state dependent; ratios within a run are the comparable quantity.** The October end-to-end run gave the same picture
  (B/A 34x, reference/optimized 7.2x, hybrid/PQC 1.04).
- Wall-clock timing in CPython on Windows; no CPU pinning, no cycle counter.
- SLH-DSA reference figures rest on n = 3 signatures. The historical ~15.2 s reference signing figure is preserved in
  `results/layer2/signature_benchmarks.csv` but is not reproduced; no implementation-independent SLH-DSA latency is claimed.

## 10. Hybrid key derivation

`key = HKDF-SHA256(ikm = ss_ECDH || ss_ML-KEM, salt = none, info = "qsfd-session|<suite>|<txn_id>", 32 bytes)`.
A simple concatenation combiner; not a standardized hybrid (e.g. X-Wing) and not analysed formally here.

## 11. What is not claimed

No production readiness, no constant-time or side-channel guarantees for either backend, no liboqs numbers, no KAT-level
conformance, no TLS/KEMTLS handshake, no network measurements, no claim that these numbers transfer to other hardware.
