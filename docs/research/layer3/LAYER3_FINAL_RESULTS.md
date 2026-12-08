# QSFD Layer 3: Final Results (small-scale Shor and Grover)

Date: 2026-12-08. Protocol: [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md) (written before the final runs).
Code: `src/quantum_attacks/` (shor.py, grover.py, circuit_tools.py). Runners: `scripts/layer3/`.
Data: `results/layer3/{raw,processed,tables,figures}`. Notebook: `research/layer3/Layer_3_Quantum_Attack_Analysis.ipynb`.
Environment: Python 3.14.3, Qiskit 2.5.2, Qiskit Aer 0.17.2, qiskit-ibm-runtime 0.49.0 (FakeMarrakesh).

## 1. Research question
RQ-L3: What do experimentally implementable small-scale Shor and Grover algorithms demonstrate about the
theoretical quantum threat to contemporary public-key and symmetric cryptography, and what circuit-resource,
noise and hardware limitations prevent these demonstrations from constituting practical cryptographic attacks?

## 2. What this layer does not claim
QSFD did not break RSA-3072, ECC P-256 or AES-256, did not demonstrate practical cryptanalysis or quantum
advantage, and does not show present IBM hardware can attack banking cryptography. All cryptographic-scale cost
numbers below are literature estimates and are labelled `source_type = literature` in the tables.

## 3. Methods summary
- **Shor (L3-E1..E5).** Full pipeline: gcd check, QPE order finding (t = 2n counting qubits, n work qubits; 12
  qubits for N = 15), continued fractions (`Fraction.limit_denominator(N)`), order validation (a^r = 1 mod N), even
  order, gcd(a^(r/2) +- 1, N). Factors are never hard-coded. Two constructions:
  - *compiled*: SWAP/X multipliers specific to N = 15 that skip controlled powers equal to 1 mod 15. That skip uses
    knowledge of the order; this is a demonstration device, as in the published small-N experiments.
  - *generic*: each controlled multiplier is a permutation unitary built without order knowledge, synthesised by
    the transpiler. Correct for any N, but its gate count grows exponentially with register size.
- **Grover (L3-E6..E11).** Phase oracle (X mask + multi-controlled Z), standard diffusion, n = 2..6, three marked
  states per n, iteration sweep k = 0..2 k_opt + 1.
- **Noise.** Depolarizing grid p2 in {0, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2}, p1 = p2/10, readout = p2,
  and the FakeMarrakesh backend noise model (same device family as the historical hardware runs).
- **Statistics.** Seeds x shots: 10 x 2048 (Shor), 5 x 2048 (Grover). Wilson 95% intervals on pooled counts,
  mean/SD across seeds, total variation distance (TVD) to the exact ideal distribution. No hypothesis tests were
  tuned after seeing data; negative and unexpected results are reported.
- **Deviation from protocol (recorded in the protocol).** Noisy Shor runs use one density-matrix evolution per
  configuration with shots split into seed blocks, instead of independent trajectory runs (runtime). The generic
  circuit under FakeMarrakesh noise could not be simulated: device routing spreads it over 19 physical
  qubits, beyond density-matrix memory; this cell is marked "not simulated" rather than replaced.

## 4. Shor results
### 4.1 Ideal (L3-E1/E2), `results/layer3/processed/shor_ideal.csv`
| Case | Order-recovery rate | Factoring rate | Theory | Uniform-random baseline (factoring) |
|---|---|---|---|---|
| N = 15, compiled, all 6 bases | ~0.50 each | ~0.50 each | 0.50 | 0.086 (r = 4), 0.160 (r = 2) |
| N = 15, generic, all 6 bases | ~0.50 each | ~0.50 each | 0.50 | as above |
| N = 21, a = 2, generic | 0.320 | 0.320 | 0.322 (order) | 0.051 |

The measured QPE distribution matches the exact distribution (TVD ~0.017 = shot noise; figure
`shor_phase_distribution.png`). Outcomes m = 64 and 192 give r = 4 and factor 15 = 3 x 5; m = 0 gives no
information; m = 128 gives r = 2, which fails order validation for a = 2.

**Caveat on the factoring rate.** A uniformly random phase register still factors 15 at 8.6-16%, because
multiples of the true order also split 15. Factor rate is therefore always reported beside this baseline and the TVD.

### 4.2 Noise (L3-E3), `shor_noise.csv`, figure `shor_noise.png`
| p2 | compiled factoring / TVD | generic factoring / TVD |
|---|---|---|
| 0 | 0.499 / 0.017 | 0.496 / 0.017 |
| 0.001 | 0.479 / 0.054 | 0.456 / 0.059 |
| 0.005 | 0.409 / 0.230 | 0.421 / 0.229 |
| 0.01 | 0.350 / 0.402 | 0.344 / 0.414 |
| 0.05 | 0.129 / 0.902 | 0.130 / 0.902 |
| FakeMarrakesh | 0.405 / 0.229 (348 2q gates after routing) | not simulated (memory) |

**Unexpected result, kept.** The two constructions degrade almost identically although the generic circuit has
about 8x more CX gates. A control run with readout error off (p2 = 0.01: 0.361 compiled vs 0.346 generic) confirms
the gate noise is applied. The explanation is the N = 15 instance: the target distribution has four peaks, the
order is 4, and many error locations either act after the work register stops mattering or leave the counting
register's coarse phase intact. This robustness is specific to tiny N with tiny order and is not evidence about
cryptographic N, where r (and the number of output peaks) can be of order N.

### 4.3 Resources (L3-E4), `shor_resources.csv`
| Circuit | Qubits | 2q gates (all-to-all) | 2q gates (FakeMarrakesh) |
|---|---|---|---|
| Compiled N = 15 | 12 | 230 | 348 |
| Generic N = 15 | 12 | 1858 | 2131 (19 active qubits) |
| Generic N = 21 | 15 | 40121 | 46575 |

Going from N = 15 to N = 21 multiplies the generic gate count by ~22. The generic construction is therefore not a
path to large N; scalable Shor needs reversible modular arithmetic (Beauregard 2003; Haner et al.; Gidney & Ekera 2021).

### 4.4 Hardware decision (L3-E5)
No QPU job. The device noise model already shows the compiled circuit factoring well above chance, the compiled
circuit embeds the order, and hardware factoring of 15 is long documented (Vandersypen et al. 2001; Monz et al. 2016).
A run would characterise one device, not RSA, so it fails the cost discipline.

## 5. Grover results
### 5.1 Historical baseline (L3-E6), `grover_historical.csv`, figure `grover_historical_comparison.png`
The 2-qubit circuit from `scripts/ibm_quantum/hw_common.py::grover` was reproduced and verified equal to the new
generic oracle. Ideal 1.000; stored historical results unchanged: noisy Aer 0.9678, ibm_marrakesh pooled 0.9460
(5 jobs, qubits [135, 139]). No new hardware job.

### 5.2 Iteration sweep (L3-E8), `grover_iterations.csv`, figure `grover_iterations.png`
For n = 2..5 and all three marked states, measured success follows sin^2((2k+1) theta) within shot noise at every
k, including k = 0 (1/N), below-optimal, k_opt, and the over-rotation beyond k_opt. Oracle correctness is
independent of the marked state (tests: `oracle_marks_only`).

### 5.3 Noisy scaling (L3-E7/E9), `grover_scaling.csv`, figure `grover_noise_scaling.png`
Mean success at k_opt over three marked states:

| n | 2q gates | ideal | p2 = 0.001 | p2 = 0.005 | p2 = 0.01 | FakeMarrakesh | random 1/N |
|---|---|---|---|---|---|---|---|
| 2 | 2 | 1.000 | 0.995 | 0.977 | 0.957 | 0.987 | 0.25 |
| 3 | ~26 | 0.946 | 0.922 | 0.835 | 0.739 | 0.879 | 0.125 |
| 4 | 87 | 0.961 | 0.889 | 0.653 | 0.444 | 0.712 | 0.0625 |
| 5 | ~313 | 0.999 | 0.767 | 0.269 | 0.093 | 0.308 | 0.031 |
| 6 | ~1076 | 0.996 | 0.396 | 0.028 | 0.017 | 0.032 | 0.016 |

Two-qubit gate count grows roughly 3.5x per added qubit (multi-controlled Z decomposition times sqrt(2) more
iterations). Under device-level noise the amplification left over is ~2x random at n = 6 and none at p2 = 0.01.

### 5.4 Hardware decision (L3-E10)
No QPU job: the 2-qubit hardware point exists, and simulation predicts larger instances would mostly measure noise.

### 5.5 Query complexity (L3-E11), `grover_queries.csv`, figure `grover_oracle_queries.png`
Classical search needs (N+1)/2 expected, N-1 worst-case oracle queries; Grover needs k_opt ~ (pi/4) sqrt(N).
This is a statement about oracle calls only. No wall-clock comparison is made: simulating Grover classically is
slower than classical search at every size tested.

## 6. From toys to cryptography (L3-E12), `tables/literature_resource_estimates.csv`, `toy_vs_literature_resources.csv`
| Target | Logical qubits | Gate cost | Source |
|---|---|---|---|
| RSA-2048 | ~6,200 (3n + 0.002 n lg n) | 2.7e9 Toffoli; ~20 M physical qubits, ~8 h | Gidney & Ekera 2021 |
| RSA-3072 | 6,146 | 9.9e9 Toffoli | Roetteler et al. 2017; Gidney & Ekera 2021 |
| ECC P-256 | 2,330 | ~1.3e11 Toffoli | Roetteler et al. 2017 |
| AES-256 key search | - | ~2^128 sequential oracle calls; G-cost x depth ~2^285-2^298 | Grover 1996; Jaques et al.; NIST |
| QSFD compiled Shor N = 15 | 12 | 230 CX | this work |

The largest QSFD Shor circuit is ~500x fewer qubits and ~10^7x fewer gates than RSA-2048 estimates that already
assume error-corrected logical qubits. The gap is not one of scale alone: the toy circuit does not contain the
modular-arithmetic machinery a real attack needs.

**AES-256.** Grover halves the exponent: ~2^128 oracle calls, each a full reversible AES evaluation, executed
serially (P parallel machines give only a sqrt(P) speed-up). AES-256 remains at NIST category 5 margin.

## 7. Threat matrix (L3-E13), `tables/quantum_threat_matrix.csv`
| Layer 2 primitive | Quantum attack | Status |
|---|---|---|
| RSA / ECDH (X25519) / ECDSA | Shor | Broken by a large fault-tolerant machine; harvest-now-decrypt-later risk for recorded traffic |
| ML-KEM-768, ML-DSA-65, SLH-DSA | none known beyond generic | Not tested here; rests on FIPS 203/204/205 and lattice/hash literature |
| AES-256-GCM | Grover | Effective ~128-bit security; adequate |
| SHA-256 / SHA3 | Grover / BHT | Preimage ~2^128; adequate |
| Hybrid ECDH + ML-KEM | Shor removes the ECDH half only | Session key still protected by ML-KEM (Layer 2 test confirms dependence on both secrets) |

The Layer 1 fraud score is independent of cryptographic quantum risk: a high-risk transaction is not more exposed
to Shor, and no Layer 3 model is trained or evaluated on fraud labels.

## 8. Hypotheses (from the protocol)
- H1 (ideal Shor matches theory): supported, N = 15 all bases and N = 21.
- H2 (noise degrades Shor towards the uniform baseline): supported, but more slowly than expected and almost
  independently of gate count at N = 15 (Section 4.2).
- H3 (Grover follows sin^2((2k+1) theta), including overshoot): supported, n = 2..5.
- H4 (noisy Grover loses amplification as n grows): supported; near random by n = 6 under device-level noise.
- H5 (generic resources grow exponentially): supported (1.9k to 40k CX from N = 15 to 21).

## 9. Answers to RQ-L3
**A. What was demonstrated.** End-to-end Shor factoring of 15 (and order finding for 21) from measured data at the
theoretical rate, with no hard-coded factors; Grover amplification matching theory for up to 32 items and the
historical 2-qubit hardware result reconfirmed.

**B. What it implies about the threat.** The algorithms work as theory says, so the threat to RSA/ECC is real in
principle and conditional on fault-tolerant hardware; the threat to AES-256 is a square-root speed-up that leaves
a 128-bit margin.

**C. What prevents a practical attack.** Resources (12 qubits/230 CX versus thousands of logical qubits and 10^9+
Toffolis), construction (the compiled circuit embeds the answer; the generic one grows exponentially), and noise
(Grover amplification gone by ~1,000 two-qubit gates at device-level error rates; no error correction).

**D. Consequence for QSFD.** Replace Shor-vulnerable key exchange and signatures with ML-KEM/ML-DSA (Layer 2 does,
in hybrid mode), keep AES-256-GCM, and treat recorded classical-only traffic as exposed in the long term.

## 10. Limitations
Simulation only; one noise-model family plus one device model; N = 15 and 21 are degenerate instances; literature
costs are taken as published, not re-derived; no hardware run in this layer.

## 11. Reproduction
```
python scripts/layer3/run_shor_experiments.py
python scripts/layer3/run_grover_experiments.py
python scripts/layer3/build_layer3_tables.py
python scripts/layer3/make_layer3_figures.py
python scripts/layer3/build_layer3_notebook.py
python -m pytest tests/test_layer3_quantum_attacks.py -q
```
