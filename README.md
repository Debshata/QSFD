# Quantum-Secure Fraud Detection System (QSFD)

QSFD is an experimental financial-security platform investigating **where quantum machine learning, post-quantum
cryptography, and simulated quantum key distribution provide measurable value within an integrated fraud-aware
architecture** — and where they do not. Rather than assuming quantum methods must outperform classical
alternatives, the project uses controlled experiments, strong classical controls, and pre-specified protocols to
identify both benefits and boundaries.

> **This project does not claim quantum supremacy.** It provides: (1) a statistically supported QML
> architecture-level improvement, (2) rigorous evidence establishing the *boundary* of that improvement, (3) a
> real post-quantum cryptography implementation and benchmark, (4) a controlled BB84 simulation, (5) a
> cost-constrained Layer 1 → Layer 2 integration experiment, (6) small-scale, simulated Shor and Grover experiments
> that quantify why today's quantum circuits are far from breaking RSA, ECC or AES, and (7) reproducible positive
> *and* negative results.

## Central Research Question

*Where do quantum and post-quantum techniques provide measurable utility, where do they fail to provide
additional utility, and what practical trade-offs emerge when they are integrated into a fraud-aware financial
security architecture?*

This decomposes into four investigated dimensions:

| Dimension | Question |
|---|---|
| **A. Quantum machine learning** | Can quantum model design improve the stability and predictive behavior of a variational quantum fraud detector? |
| **B. Quantum utility boundary** | Does that improvement translate into superiority or incremental utility over strong classical fraud-detection methods? |
| **C. Quantum-secure systems** | How can fraud intelligence, post-quantum cryptography, and simulated QKD coexist in an integrated architecture, and what trade-offs result? |
| **D. Quantum threat** | What do small, implementable Shor and Grover circuits show about the quantum threat to the cryptography Layer 2 protects against, and what keeps them from being practical attacks? |

A conceptual insight emerges from dimension C that shapes the whole architecture:

> **FRAUD RISK ≠ CRYPTOGRAPHIC QUANTUM RISK.** *"How suspicious is this transaction?"* (Layer 1) and *"what
> cryptographic protection should this transaction receive?"* (Layer 2) are related but not equivalent questions.
> A low-fraud-probability transaction is not thereby exempt from post-quantum protection; a high-fraud-probability
> transaction is not automatically more vulnerable to Shor's algorithm.

![Refined architecture: fraud risk vs cryptographic risk](artifacts/figures/diagrams/refined_fraud_vs_crypto_risk.png)

## System Architecture

![Overall QSFD architecture](artifacts/figures/diagrams/overall_architecture.png)

**Every security profile, including BASELINE, uses full AES-256-GCM authenticated encryption plus a real
key-establishment algorithm.** Fraud risk controls only *additional* protection layered on top — it never weakens
the baseline.

## Research Questions

| # | Question | Answer | Evidence |
|---|---|---|---|
| RQ1 | How do strong classical and quantum models compare for highly imbalanced fraud detection? | Classical (XGBoost) leads on both production and controlled benchmarks | `docs/research/layer1/QUANTUM_GATE_RESULT.md` |
| RQ2 | Can observable locality materially improve a variational quantum fraud classifier without increasing quantum resources? | **Yes — statistically supported** | 20-seed paired experiment, below |
| RQ3 | Does the improved QML representation provide statistically verified incremental utility beyond strong classical controls? | **No — not verified** | Classical capacity control, below |
| RQ4 | What overhead arises from introducing standardized post-quantum primitives into the transaction-security layer? | Substantial and strongly implementation-dependent: compiled `pqcrypto` is 3.4-62x faster than the pure-Python reference; SLH-DSA-128s signing stays ~1.3 s even compiled; end to end, compiled PQC costs ~28× classical and the reference ~10× compiled | `docs/research/layer2/PQC_FINAL_RESULTS.md` |
| RQ5 | Does the implemented BB84 simulator reproduce expected eavesdropping/noise behavior? | **Yes, under stated simulation conditions** (30/30 trials) | `results/layer2/bb84_summary.csv` |
| RQ6 | Can Layer 1 risk intelligence improve Layer 2 security orchestration under a pre-specified operational cost budget? | **Not under the tested configurations** | `docs/research/integration/LAYER1_LAYER2_INTEGRATION_EXPERIMENT_RESULTS.md` |
| RQ7 | What architectural lesson emerges from integrating fraud risk, QML, PQC, and simulated QKD? | Fraud risk and cryptographic-quantum-threat posture must be modeled as separate axes, not one derived from the other | See diagram above |
| RQ8 | What do small-scale Shor and Grover demonstrations show about the quantum threat to RSA/ECC/AES, and what limits them? | The algorithms behave as theory predicts at toy scale (factor 15, search 32 items); resource, construction and noise gaps of many orders of magnitude separate them from real keys | `docs/research/layer3/LAYER3_FINAL_RESULTS.md` |

## Layer 1 — Fraud Detection

### The Experimental Progression

![Layer 1 experimental workflow](artifacts/figures/diagrams/layer1_experimental_workflow.png)

**Classical baselines** established first (Logistic Regression, Random Forest, XGBoost — production, Isolation
Forest). **Conventional QML** (QSVM, VQC, QNN) evaluated next on a controlled subset — none beat the classical
baselines. Rather than stopping there, the project asked whether the limitation was partly *architectural*, and
investigated structured topologies, quantum kernels, anomaly detection, data re-uploading, and initialization
strategies — most of these hypotheses were **rejected under stronger validation** (see
[Negative Results](#negative-results)). One candidate survived: changing the QNN's *measurement observable*.

### The Local-Sum Observable Finding

![Global vs Local-Sum measurement](artifacts/figures/diagrams/global_vs_localsum_diagram.png)

Holding circuit resources constant, changing the measurement from a **global** observable (one joint measurement
across all qubits) to a **local-sum** observable (the average of per-qubit local measurements) produced a
statistically supported improvement in fraud-ranking performance, validated across 20 paired random seeds:

| | Global QNN | Local-Sum QNN |
|---|---:|---:|
| Mean PR-AUC (20 seeds) | 0.8077 | **0.8612** |
| Std | 0.073 | 0.051 |

**Mean paired delta: +0.0536** · **Bootstrap 95% CI: [+0.0149, +0.0913]** (excludes zero) · **Wilcoxon p = 0.0086**
· **Permutation p = 0.0072** · **Local-Sum won 13/20 seeds**, not driven by any single outlier.

Gradient diagnostics show the Local-Sum observable's gradient norm is smaller *and* less variable across seeds at
every training checkpoint than the Global observable's — **consistent with improved optimization stability**,
not with larger/healthier gradients or proof of barren-plateau elimination. This is a conservative, evidence-scoped
claim, not a causal one.

### The Classical Capacity Control — Establishing the Boundary

The Local-Sum result answers *"does quantum model design matter?"* — yes. It does not by itself answer the harder
question: *"does the improved quantum representation provide information an equivalent classical nonlinear
representation cannot?"*

| Architecture | PR-AUC |
|---|---:|
| XGBoost alone | 0.9613 |
| XGBoost + Local-Sum QNN | 0.9665 |
| XGBoost + matched classical nonlinear control | **0.9671** |

The classical control's point estimate is *higher* than the quantum-augmented ensemble's, and neither delta
excludes zero on a paired bootstrap. **Answer: not verified.** This is the boundary of the Local-Sum finding, and
it is reported with the same weight as the positive result above.

### What Layer 1 Establishes / Does Not Establish

| Establishes | Does Not Establish |
|---|---|
| Local-Sum observable significantly improves the matched Global-observable QNN (statistically supported) | Quantum beats XGBoost |
| The improvement is consistent with reduced optimization variance | Barren-plateau elimination (not proven) |
| Quantum model *design* materially affects fraud-ranking performance | System-level or incremental quantum predictive advantage |

## Layer 2 — Quantum-Secure Financial Security

QML addresses *prediction*; PQC addresses *cryptographic resilience against future quantum-capable adversaries*
— a different problem entirely. Layer 2 implements and benchmarks all three security tracks:

| Track | Algorithms | Purpose |
|---|---|---|
| Classical cryptography | AES-256-GCM, RSA-3072, ECC/P-256 | Symmetric payload protection + classical key establishment/signatures |
| Post-quantum cryptography | ML-KEM-768, ML-DSA-65, SLH-DSA-SHA2-128s (standardized descendants of CRYSTALS-Kyber, CRYSTALS-Dilithium, SPHINCS+) | Quantum-resistant key establishment + signatures |
| Simulated QKD | BB84 (software simulation) | Information-theoretic eavesdropper detection, **not** physical key distribution |

### Cryptographic Protection Flow

![Layer 2 cryptographic workflow](artifacts/figures/diagrams/layer2_crypto_workflow.png)

Post-quantum key/signature material is substantially larger than classical equivalents (ML-DSA-65's signature is
~47× ECDSA's; SLH-DSA's is ~112×), and signing latency varies by algorithm. ML-DSA's rejection-sampling loop gives
signing the widest spread of any lattice operation (reference ML-DSA-65 sign: median 45 ms, range 25-143 ms, n = 30),
and SLH-DSA-SHA2-128s signing takes 4.3 s in the pure-Python reference (n = 3) and 1.3 s compiled. The project
evaluates both a reference pure-Python backend and a compiled optimized backend (`pqcrypto`), so implementation
overhead can be separated from primitive-level cost. An earlier ~15 s reference SLH-DSA figure is preserved as history
and is not reproduced. Native `liboqs` could not be built (no CMake/MSVC); **no liboqs measurements exist**.

**PQC layer results** ([`PQC_FINAL_RESULTS.md`](docs/research/layer2/PQC_FINAL_RESULTS.md),
[`PQC_IMPLEMENTATION_AUDIT.md`](docs/audits/PQC_IMPLEMENTATION_AUDIT.md)):

- The two independent backends interoperate (keys, ciphertexts and signatures cross between them) for all eight
  parameter sets: 65/65 checks. NIST known-answer vectors were not available offline and are not claimed.
- In one banking-transaction workflow (sign, key establishment, AES-256-GCM, replay check, decrypt, verify), compiled
  ML-KEM-768 + ML-DSA-65 costs about **28×** the classical ECDH + ECDSA time, the pure-Python reference about **10×** the
  compiled one, and a hybrid (both classical and PQC) about **1.04×** PQC alone. Signing dominates.
- PQC adds a fixed ~4.4 KB per message: 15× expansion for a 314-byte transaction, 1.07× for 64 KB.
- 45/45 tamper, wrong-key and replay cases are rejected at the expected stage.
- The PQC envelope (`src/security/integration/pqc_envelope.py`) supports hybrid ECDH + ML-KEM key establishment; a test
  confirms the session key depends on *both* secrets, so breaking ECDH with Shor alone does not expose it.
- Absolute milliseconds depend on machine state (this machine ran ~2.9× slower on the re-run date); ratios are the
  comparable quantity.

Notebook 2 (section 35d) re-presents this validation from the stored artifacts, including a live envelope demo.
Older benchmark write-ups: [`LAYER2_FINAL_RESULTS.md`](docs/research/layer2/LAYER2_FINAL_RESULTS.md),
[`LAYER2_RESULTS.md`](docs/research/layer2/LAYER2_RESULTS.md), [`LAYER2_LIMITATIONS.md`](docs/research/layer2/LAYER2_LIMITATIONS.md).

### BB84 Simulation

![BB84 protocol](artifacts/figures/diagrams/bb84_protocol_diagram.png)
![BB84 intercept-resend](artifacts/figures/diagrams/bb84_intercept_resend_diagram.png)

**This is a software simulation, not physical QKD, quantum hardware, or production quantum communication.** Under
30 trials per condition at a 2000-bit raw key length: measured QBER tracked injected channel noise closely
(1%→0.89%, 5%→4.79%, 10%→9.47%), and an intercept-resend eavesdropper was **detected in 30/30 trials** at the
stated 11% acceptance threshold — a result valid under exactly these stated conditions, not a universal guarantee.

An independent, circuit-level BB84 implementation was additionally built with Qiskit + Qiskit Aer
(`src/security/qkd/bb84_qiskit.py`), preparing and measuring explicit single-qubit states rather than sampling
protocol-level probabilities. Run across the same six conditions (30 trials each, 200-bit raw keys), it agreed
closely with the protocol-level simulator (largest gap 0.62 percentage points) and detected the intercept-resend
eavesdropper in 30/30 trials at the same threshold — see
[`results/layer2/bb84_cross_implementation_comparison.csv`](results/layer2/bb84_cross_implementation_comparison.csv).
This is cross-implementation validation of simulated protocol logic; **it does not make BB84 a physical QKD
demonstration** — no photon is transmitted and no physical no-cloning property is exercised, on a simulator or on
real quantum hardware.

<!-- FINAL-RESULTS-START -->
## Final Layer 2 Results (generated from `results/final/final_results.json`)

| Area | Result (source artifact) |
|---|---|
| PQC backends | Reference Python vs. compiled `pqcrypto` 1.0.0; ML-KEM-768 keygen/encaps/decaps speedups 51x / 57x / 61x; ML-DSA-65 sign 4.8x, verify 58x (`results/layer2/pqc_backend_comparison.csv`) |
| SLH-DSA-SHA2-128s sign | reference 4.33 s (n=3) vs. pqcrypto 1.27 s: 3.4x; earlier ~15 s figure preserved as reference-implementation history |
| End-to-end (median) | classical 0.30 ms; reference PQC 72.8 ms; optimized PQC 10.2 ms; hybrid 10.5 ms |
| BB84 software | protocol vs. Qiskit MAE 0.0028, max gap 0.0065; intercept-resend QBER 0.2508 (protocol, 2000 bits) / 0.2438 (Qiskit, 500 bits) |
| IBM hardware (`ibm_marrakesh`, 5 jobs) | no-Eve QBER best/typical/worse qubit 0.0048 / 0.0094 / 0.0446; intercept-resend model clearly separable; Grover pooled success 0.9460 |
| Tests | 269 passed / 0 failed / 0 skipped |

Full tables: [`docs/research/layer2/LAYER2_FINAL_RESULTS.md`](docs/research/layer2/LAYER2_FINAL_RESULTS.md). BB84 is software-simulated at protocol and circuit level; IBM hardware runs validate selected circuits and are **not** physical QKD.
<!-- FINAL-RESULTS-END -->

## Layer 1 → Layer 2 Integration

The initial intuitive architecture might suggest *higher fraud risk → stronger quantum security*. A pre-specified
experiment (protocol committed **before** results were seen:
[`docs/protocols/LAYER2_INTEGRATION_PROTOCOL.md`](docs/protocols/LAYER2_INTEGRATION_PROTOCOL.md)) tested this
directly across four routing policies, on the production test fold (n=55,133):

| Policy | Fraud-Weighted Coverage | Benign Escalation Rate |
|---|---:|---:|
| Categorical (risk-level) | 74.32% | 0.01% |
| Continuous (probability) | 74.32% (identical — honest null result) | 0.01% |
| + Anomaly-assisted | 74.32% (no gain) | 0.05% (5× cost) |
| + Quantum-assisted (separate sample) | +1.33pp (1 extra fraud caught) | **16× cost increase** |

**Neither anomaly-assisted nor quantum-assisted routing clears the pre-specified cost budget.** This is a valid,
important systems result: *adding more sophisticated risk signals does not automatically improve security
orchestration* — rejecting a signal that costs more than it's worth is the correct engineering decision, and the
pre-specified protocol is what makes this conclusion credible rather than post-hoc.

## Layer 3 — Small-Scale Shor and Grover (Quantum Threat Analysis)

Layer 2 adopts post-quantum cryptography because of Shor's and Grover's algorithms. Layer 3 implements both at the
largest scale that is honest to simulate and measures how far they are from a real attack
(`src/quantum_attacks/`, Qiskit Aer, ideal and noisy: depolarizing grid plus the `FakeMarrakesh` device model;
protocol written before the final runs: [`EXPERIMENT_PROTOCOL.md`](docs/research/layer3/EXPERIMENT_PROTOCOL.md)).

![Layer 3: Shor and Grover pipelines and the gap to cryptographic scale](artifacts/figures/diagrams/layer3_quantum_threat.png)

**Shor.** Full pipeline: gcd check → quantum order finding (QPE) → continued fractions → order validation → gcds.
Factors are never hard-coded. Two constructions, disclosed everywhere: a *compiled* N = 15 circuit (small, but it
relies on knowing the order in advance, as published small-N demos do) and a *generic* one (no prior knowledge, but its
size explodes with N).

| Result | Value |
|---|---|
| Ideal factoring of 15, all six bases (10 seeds × 2048 shots) | ~0.50 each = theory (random-guess baseline 0.086-0.160) |
| Generic order finding for N = 21 | 0.320 vs theory 0.322 |
| Compiled N = 15 circuit | 12 qubits, 230 CX (348 two-qubit gates on the device layout) |
| Generic N = 15 → N = 21 | 1,858 → 40,121 CX |
| Compiled N = 15 under device noise model | factors 0.405 of the time |
| RSA-2048 (literature, Gidney & Ekerå 2021) | ~6,000 logical qubits, ~2.7×10⁹ Toffolis, ~20 M physical qubits |

An unexpected result is kept: for N = 15 both constructions degrade almost identically under noise despite the 8×
gate-count difference, because N = 15's output has only four peaks. This is an artefact of the tiny instance and
is not generalised.

**Grover.** Reusable phase oracle tested on several marked states, n = 2-6 qubits (4-64 items), iteration sweep from
zero to past the optimum. Ideal success follows sin²((2k+1)θ) for n = 2-5. Under the device noise model success at
the optimum is 0.987 / 0.879 / 0.712 / 0.308 / 0.032 for n = 2..6, so at 64 items (~1,000 two-qubit gates) it is
barely above random guessing (0.016). The historical 2-qubit IBM hardware result (0.9460) is unchanged. Query counts
are compared as O(N) vs O(√N) oracle calls only, never wall-clock time.

**Threat matrix for Layer 2's primitives.**

| Primitive | Quantum attack | Assessment |
|---|---|---|
| RSA-3072, ECDH, ECDSA (P-256) | Shor | Broken by a large fault-tolerant machine; recorded traffic at harvest-now-decrypt-later risk |
| ML-KEM-768, ML-DSA-65, SLH-DSA | none beyond generic | Not attacked here; rests on FIPS 203/204/205 |
| AES-256-GCM | Grover | ~2¹²⁸ sequential oracle calls; ~128-bit security, adequate |
| Hybrid ECDH + ML-KEM | Shor removes the ECDH half only | Session key still protected by ML-KEM |

No new QPU jobs were submitted: a hardware run would characterise one device, not RSA. **No claim is made that this
project has broken real RSA, ECC, or AES**, demonstrated practical cryptanalysis, or shown quantum advantage. Shor
and Grover are never trained or evaluated on fraud labels.

Results: [`LAYER3_FINAL_RESULTS.md`](docs/research/layer3/LAYER3_FINAL_RESULTS.md) ·
audit: [`LAYER3_FINAL_AUDIT.md`](docs/audits/LAYER3_FINAL_AUDIT.md) ·
notebook: [`Layer_3_Quantum_Attack_Analysis.ipynb`](research/layer3/Layer_3_Quantum_Attack_Analysis.ipynb) ·
data and figures: `results/layer3/`.

## Negative Results

Reported with the same rigor as positive findings — see
[`reports/materials/NEGATIVE_RESULTS.md`](reports/materials/NEGATIVE_RESULTS.md) for the full list:

- No quantum model beats controlled classical baselines standalone.
- Chow-Liu structural benefit is qubit-count-dependent against a matched-sparsity control.
- Neither QBoost solver beats classical boosting.
- No hybrid classical-quantum fusion beats XGBoost alone.
- The quantum anomaly detector's promising small-scale result **reversed** at larger, independent scale.
- Data re-uploading and near-zero initialization did not improve on existing baselines.
- Local-Sum QNN does not beat XGBoost, and does not beat a matched classical capacity control.
- Categorical and continuous routing behave identically on this dataset; anomaly/quantum-assisted routing fail
  their pre-specified cost budgets.
- Layer 3: Grover's advantage over random guessing is essentially gone at 64 items under device-level noise; the
  generic Shor circuit grows ~22× in gates from N = 15 to N = 21; generic Shor on the device model could not even be
  simulated (19 routed qubits exceed density-matrix memory).

## Scientifically Meaningful Contributions

| Contribution | Evidence | Establishes | Does Not Establish |
|---|---|---|---|
| 1. Empirical QML | 20 paired seeds, bootstrap/Wilcoxon/permutation | Observable-locality design improves matched QNN | — |
| 2. QML boundary | Classical capacity control | Improved QML ≠ quantum predictive advantage | Quantum superiority over XGBoost |
| 3. Research methodology | Pre-specified protocols, multi-seed, bootstrap, negative-result preservation throughout | A disciplined framework resistant to overclaiming | — |
| 4. PQC system evaluation | Real, benchmarked ML-KEM/ML-DSA/SLH-DSA implementation; native `liboqs` backend attempted | Integration feasibility + real reference-implementation cost | Universal algorithm performance (native backend unavailable in this environment) |
| 5. QKD simulation + cross-validation | 180 protocol-simulator BB84 trials + 180 independent Qiskit circuit-level trials across 6 matched conditions | Expected eavesdropping/noise behavior reproduced by two independent implementations (agreement within 0.62 pp) | Physical QKD security |
| 6. Integrated systems insight | Pre-specified routing ablation | Fraud risk and cryptographic risk must be modeled separately | Risk-adaptive security is universally ineffective |
| 7. Quantum threat quantification | Shor (N = 15, 21) and Grover (n ≤ 6), ideal + noisy, multi-seed, Wilson CIs, vs literature estimates | The algorithms work as theory says; the gap to cryptographic scale is resources, construction and noise | Any break of RSA/ECC/AES or practical quantum cryptanalysis |

Not claimed as "first" — see [`reports/materials/LITERATURE_MATRIX.csv`](reports/materials/LITERATURE_MATRIX.csv)
for what prior work already established. The contribution is methodological rigor and integration, not priority
of invention.

## Limitations

- No web dashboard or API layer exists — this is a research codebase (CLI + notebooks + tests), not a deployed
  system. See [`docs/project/PROJECT_REQUIREMENTS_TRACEABILITY.md`](docs/project/PROJECT_REQUIREMENTS_TRACEABILITY.md).
- Post-quantum benchmarks compare a pure-Python reference with the compiled `pqcrypto` package (not native liboqs, which could not be
  built here); absolute latencies are machine- and build-specific.
- IBM Quantum hardware runs validate selected circuits only (single backend, five jobs within one calibration window); they are not
  physical QKD and the full fraud classifier was not run on hardware. Layer 3 Shor/Grover work is simulation only (no new QPU jobs).
- BB84 is a software simulation with no physical channel; a second, independent Qiskit circuit-level
  implementation adds a simple bit-flip channel noise model and cross-validates the original simulator, but
  neither implementation involves a physical channel or hardware.
- No concurrency/load testing exists.
- The integration experiment's null/negative findings were measured on one dataset and threshold configuration.
- Layer 3 covers small-scale Shor (N = 15, 21) and Grover (n <= 6) only; MITM, replay and adversarial-ML attack simulations are not implemented.

Full list: [`reports/materials/LIMITATIONS.md`](reports/materials/LIMITATIONS.md),
[`reports/materials/THREATS_TO_VALIDITY.md`](reports/materials/THREATS_TO_VALIDITY.md).

## Repository Structure

```
src/
  classical_ml/       Classical fraud models (LR/RF/XGBoost/Isolation Forest)
  qml/                 Baseline quantum ML (QSVM/VQC/QNN)
  qml_experimental/    Research layer (Chow-Liu, QBoost, hybrids, observable studies)
  fraud_engine/        Production inference engine + FraudAssessment contract
  security/            Layer 2: classical/, pqc/, qkd/, policy/, integration/, benchmarking/
  quantum_attacks/     Layer 3: shor.py, grover.py, circuit_tools.py
  data/                Dataset loading, preprocessing, leakage validation
tests/                 348 tests (pytest)
scripts/
  research/            Historical Layer 1 experiment scripts
  security/            Layer 2 benchmark scripts
  integration/         Layer 1->Layer 2 policy experiment scripts
  layer3/              Layer 3 Shor/Grover experiments, tables, figures, notebook builder
  notebooks/           Notebook builder/executor scripts, conceptual diagram generator
  reports/             Final report generator
config/                YAML configuration (datasets, classical, qml, risk policy)
models/                Trained model artifacts (classical + QML)
reports/               Layer 1 evaluation reports, QML experimental results, reports/materials/ (final-report source)
results/               layer1/, layer2/, pqc/, layer3/, integration/, ibm_quantum/, final/ -- see results/RESULTS_MANIFEST.md
docs/                  project/ (traceability), protocols/ (locked splits, pre-specified protocols), research/ (all findings)
artifacts/figures/     Notebook and report figures, organized by layer + diagrams/ (Mermaid-rendered)
artifacts/diagrams_src/  Mermaid (.mmd) source for every conceptual/architecture diagram
research/              Final notebooks: Layer 1, Layer 2, and layer3/ (Layer 3)
```

## Installation

```bash
python -m pip install -r requirements.txt
```

## Running Tests

```bash
python -m pytest -q
```

348 tests, 0 failures, 0 skipped at time of writing (2026-12-08).

Reproducing the PQC results (no IBM account needed): see
[`docs/reproducibility/REPRODUCING_RESULTS.md`](docs/reproducibility/REPRODUCING_RESULTS.md).

```bash
python scripts/security/run_pqc_conformance.py
python scripts/security/analyze_pqc_backends.py
python scripts/security/run_pqc_banking_experiments.py
```

Reproducing Layer 3 (simulation only, no IBM account needed; the two experiment scripts take ~30 min):

```bash
python scripts/layer3/run_shor_experiments.py
python scripts/layer3/run_grover_experiments.py
python scripts/layer3/build_layer3_tables.py
python scripts/layer3/make_layer3_figures.py
```

IBM Quantum credentials, if ever needed, go in a local `.env` (template: `.env.example`); never commit them.

## Research Notebooks

```bash
python scripts/notebooks/build_notebook_1.py && python scripts/notebooks/execute_notebooks.py research/01_Layer1_Fraud_Detection_Research.ipynb
python scripts/notebooks/build_notebook_2.py && python scripts/notebooks/execute_notebooks.py research/02_Layer2_Quantum_Secure_Cryptography_Research.ipynb
python scripts/layer3/build_layer3_notebook.py && jupyter nbconvert --to notebook --execute --inplace research/layer3/Layer_3_Quantum_Attack_Analysis.ipynb
```

All load real, previously-computed artifacts (never retrain expensive models inline) and run in well under a
minute each. Diagrams are Mermaid (`.mmd` source in `artifacts/diagrams_src/`, rendered via
`scripts/notebooks/make_conceptual_diagrams.py`, which requires Node.js/`npx`).

## Reproducibility

- Global seed 42, propagated through Python/NumPy/scikit-learn/XGBoost/Qiskit RNGs.
- Locked quantum research subset: [`docs/protocols/locked_split.json`](docs/protocols/locked_split.json) (fingerprint `2da40ffb169cd76b`).
- Integration experiment protocol committed before results were seen: [`docs/protocols/LAYER2_INTEGRATION_PROTOCOL.md`](docs/protocols/LAYER2_INTEGRATION_PROTOCOL.md).
- Every figure/table in the notebooks and final report cites its source artifact.

## Future Work

Still deferred: MITM, replay, brute-force, and adversarial ML (evasion/poisoning) attack simulations; QKD-specific
attacks beyond intercept-resend; formal cryptographic migration-risk analysis; a production dashboard/API. See
[`reports/materials/FUTURE_WORK_LAYER3.md`](reports/materials/FUTURE_WORK_LAYER3.md) (historical scope document).

## Responsible Interpretation

This project's quantum findings are scoped narrowly and deliberately: a real, statistically validated
architecture-level result exists (Local-Sum observable design), and it does not extend to claims of quantum
superiority, quantum supremacy, or physical quantum-secure communication. Layer 3's Shor and Grover runs are
textbook-scale demonstrations; every cryptographic-scale cost quoted is a literature estimate. Readers — researchers, evaluators, or
recruiters — should come away understanding both what worked and what did not, and why each boundary matters.

## Citation

See [`CITATION.cff`](CITATION.cff).

## Full Documentation Index

- [`docs/RESEARCH_INDEX.md`](docs/RESEARCH_INDEX.md) — where every finding and its evidence lives
- [`docs/research/CLAIM_EVIDENCE_MATRIX.md`](docs/research/CLAIM_EVIDENCE_MATRIX.md), [`results/RESULTS_MANIFEST.md`](results/RESULTS_MANIFEST.md)

- [`docs/project/PROJECT_REQUIREMENTS_TRACEABILITY.md`](docs/project/PROJECT_REQUIREMENTS_TRACEABILITY.md)
- [`docs/research/layer1/`](docs/research/layer1/), [`docs/research/layer2/`](docs/research/layer2/), [`docs/research/layer3/`](docs/research/layer3/), [`docs/research/integration/`](docs/research/integration/), [`docs/research/literature/`](docs/research/literature/)
- [`reports/materials/`](reports/materials/) — literature review, claim-evidence matrix, figure/table/equation indices, final report DOCX source material
- [`QSFD Minor Project Report.docx`](QSFD%20Minor%20Project%20Report.docx) — the complete standalone research report
