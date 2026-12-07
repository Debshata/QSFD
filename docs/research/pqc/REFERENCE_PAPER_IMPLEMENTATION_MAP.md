# Reference paper to implementation map (PQC layer)

This maps each supplied reference paper to what QSFD implements, measures or deliberately does not do.
Text was extracted from the supplied PDFs with `pypdf`; numbers below are quoted from those extractions.

## Historical vs. standardized parameters

The supplied CRYSTALS papers describe **pre-standard** designs. QSFD implements the **final NIST standards**
(FIPS 203/204/205, August 2024). Their byte sizes differ, so paper figures must not be compared to QSFD
measurements as if they were the same algorithm.

| Item | Paper (historical) | QSFD (FIPS standard, measured) |
|---|---|---|
| Kyber / ML-KEM-768 | Round-1 Kyber (2018 paper): q = 7681, pk 1088 B, sk 2400 B, ct 1184 B | ML-KEM-768: q = 3329, pk 1184 B, sk 2400 B, ct 1088 B, ss 32 B |
| Dilithium / ML-DSA-65 | 2018 "recommended" set: (k, l) = (5, 4), pk 1472 B, sig 2701 B | ML-DSA-65: (k, l) = (6, 5), pk 1952 B, sig 3309 B |
| SPHINCS+ / SLH-DSA | not in supplied papers | SLH-DSA-SHA2-128s: pk 32 B, sig 7856 B; -128f: sig 17088 B |

Sizes in the right column are asserted in `tests/test_pqc_envelope.py` and recorded in `results/layer2/pqc_conformance.json`.

## Paper-by-paper

| Paper | What it contributes | Used in QSFD as | Not reproduced / not claimed |
|---|---|---|---|
| Bos et al., *CRYSTALS-Kyber: a CCA-secure module-lattice-based KEM* (EuroS&P 2018) | Kyber design, FO transform with implicit rejection, Haswell cycle counts (AVX2) | Background for ML-KEM; implicit rejection is tested (tampered ciphertext gives a different secret, then the AES-GCM tag fails) | Cycle counts (no cycle-accurate timer, no AVX2 build); Round-1 parameters |
| Ducas et al., *CRYSTALS-Dilithium* (TCHES 2018, DKLLSS18) | Fiat-Shamir with aborts, expected 4-7 signing repetitions, public-key compression | Background for ML-DSA; explains the signing-latency spread seen in `results/pqc/backend_summary.csv` (sign has larger SD and P95/median than verify) | NTT/AVX2 cycle measurements; 2018 parameter sets |
| Schwabe, Stebila, Wiggers, *Post-Quantum TLS Without Handshake Signatures* (KEMTLS, CCS 2020) | Signatures cost more bytes than KEMs; KEM-based authentication | Motivates reporting signature bytes separately from KEM bytes in the wire-size table | No TLS / KEMTLS handshake is implemented; QSFD is a message-level envelope |
| Tzinos et al. 2022 (TLS 1.3 + OQS) | Median and P95 handshake latency over thousands of runs | Methodology: report median and P95, not only means | Network emulation; liboqs/OpenSSL handshakes |
| *The Performance of Post-Quantum TLS 1.3* (supplied PDF) | - | **Not used: the PDF has no text layer** and no OCR tool was available, so nothing is cited from it | Everything |
| Algar-Fernandez et al. 2026 (*Computers* 15:116, Python TCP testbed) | Python-level PQC cost, 10 repetitions, mean and 95% CI, Windows 11 | Closest methodological analogue: Python, Windows, wall-clock timing. QSFD uses more repetitions (200 / 100) and a bootstrap CI of the median | Their TCP testbed and their numbers |
| Fitzgibbon & Ottaviani 2024 (*Cryptography* 8:21, Raspberry Pi 4, liboqs 0.7.1) | Constrained-device liboqs timings, triplicate means | Context that absolute numbers are platform-specific | liboqs measurements (liboqs native build failed here, so **no liboqs numbers exist**) |
| da Costa et al. 2022 (*IEEE Access*, Kyber on SoC FPGA for smart meters) | Software 12.8 / 20.4 / 30.6 ms vs. HW/SW 4.1 / 5.9 / 8.3 ms for Kyber-512/768/1024 on Cortex-A9 | Context that implementation choice (software vs. accelerator) changes cost by large factors, the same question QSFD asks for reference vs. compiled software | FPGA work |

## Consequences for QSFD claims

- QSFD compares **two software backends on one desktop CPU**. It does not compare against published cycle counts.
- "Speedup" means reference median / optimized median for the same operation on the same machine, nothing more.
- Conformance evidence is cross-backend interoperability (two independent codebases accept each other's keys,
  ciphertexts and signatures), **not** NIST/ACVP known-answer tests, which were not available offline.
