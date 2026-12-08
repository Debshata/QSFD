# Layer 3 reference papers and how QSFD uses them

The supplied PDFs were text-extracted with `pypdf`. Two had no usable text layer and are cited only by their
bibliographic identity, not by quoted content: Grover's 1996 STOC paper (scanned images) and Beauregard 2003
(`175-185.pdf`, fonts without a Unicode map). Two supplied files (`s41598-021-95973-w.pdf` and its "(1)" copy)
are byte-identical. Numbers below are quoted from the extracted text; every "literature" value elsewhere in
Layer 3 comes from this table and is labelled as literature, never as a QSFD measurement.

## Papers

| Paper | Problem and algorithm | Setup | Key result (as stated in the paper) | Limitation | QSFD use |
|---|---|---|---|---|---|
| Grover, *A fast quantum mechanical algorithm for database search*, STOC 1996 | Unstructured search, O(sqrt N) oracle queries | theory | (text not extractable; standard result) | - | Defines the search problem and query model for L3-E7/E8/E11 |
| Brassard, Hoyer, Mosca, Tapp, *Quantum amplitude amplification and estimation*, 2000 (quant-ph/0005055) | Amplitude amplification: success after k rounds sin^2((2k+1)theta), expected ~1/sqrt(a) applications | theory | quadratic speedup over classical repetition is optimal up to constants | asymptotic, noiseless | Supplies the sin^2 law and k_opt tested in L3-E8 |
| Beauregard, *Circuit for Shor's algorithm using 2n+3 qubits*, QIC 3(2):175-185, 2003 | Shor order finding with QFT-based modular arithmetic | circuit construction | 2n+3 qubits (via Proos-Zalka and Gidney-Ekera, which cite it) | O(n^3) depth; (text not extractable) | Example of a scalable modular multiplier that QSFD does **not** implement |
| Haner, Roetteler, Svore, *Factoring using 2n+2 qubits with Toffoli based modular multiplication*, 2017 (arXiv:1611.07995) | Shor with Toffoli-only modular multiplication | circuit construction, simulation | 2n+2 qubits, depth O(n^3), gate count O(n^3 log n); adder Toffoli count 8n(log2 n - 2) + O(1) | logical circuit, no error correction | Contrasts with QSFD's generic permutation unitary, whose cost is exponential in n |
| Skosana and Tame, *Demonstration of Shor's factoring algorithm for N = 21 on IBM quantum processors*, Sci. Rep. 11:16599, 2021 | Compiled order finding, N = 21, a = 4 (order 3) | 5 qubits (3 control + 2 work) on ibmq_casablanca and ibmq_toronto | 25 CX gates, depth 35 after transpilation; TVD to ideal 0.169 (toronto) and 0.178 (casablanca) | compiled circuit uses knowledge of the answer; acknowledged | Closest published analogue to QSFD's compiled circuit and to L3-E5; QSFD adopts TVD as a metric |
| Gidney and Ekera, *How to factor 2048 bit RSA integers in 8 hours using 20 million noisy qubits*, Quantum 5:433, 2021 | Optimized Shor with windowed arithmetic, surface code | physical cost model: gate error 1e-3, 1 us cycle, 10 us reaction | RSA-2048: 20 million physical qubits, 8 hours; abstract circuit 3n + 0.002 n lg n logical qubits, 0.3 n^3 + 0.0005 n^3 lg n Toffolis; Toffoli+T/2 count 2.7 billion (n = 2048) and 9.9 billion (n = 3072) | assumes a fault-tolerant machine that does not exist | Literature anchor for the RSA gap in L3-E12 |
| Proos and Zalka, *Shor's discrete logarithm quantum algorithm for elliptic curves*, 2003 (quant-ph/0301141) | Shor for ECDLP over GF(p) | logical-qubit estimates | 160-bit ECC: ~1000 qubits vs ~2000 for RSA-1024; total roughly 6n qubits | logical counts only | ECC is a smaller quantum target than RSA at equal classical security |
| Roetteler, Naehrig, Svore, Lauter, *Quantum resource estimates for computing elliptic curve discrete logarithms*, ASIACRYPT 2017 | Shor ECDLP with simulated Toffoli networks for point addition | LIQUi\|> simulation, NIST curves | P-256: 2330 logical qubits; RSA-3072: 6146 qubits. Gidney-Ekera Table 1 lists this construction as 9n + O(lg n) qubits and 448 n^3 lg n + 4090 n^3 Toffolis, i.e. 130 billion at n = 256 | logical counts; no error-correction overhead | Literature anchor for the P-256 row of the threat matrix |
| Mandal, Anand, Rahman, Sarkar, Isobe, *Implementing Grover's on AES-based AEAD schemes*, Sci. Rep. 14:21105, 2024 | Grover key search with full reversible cipher oracles (Rocca-S, AEGIS-128, Tiaoxin-346) | Qiskit circuits, cost estimates under NIST MAXDEPTH | quotes NIST's G-cost x depth thresholds: 2^170 / 2^233 / 2^298 for AES-128/192/256, later revised to 2^157 and 2^285 for AES-128 and AES-256 (Jaques et al.); oracle for AEGIS-128 alone needs ~5.2 million CNOTs and width 6496 | estimates, not executions | Literature anchor for the AES-256 row and for "a Grover oracle for a real cipher is enormous" |

## Concept to evidence

| Paper concept | QSFD implementation | Experiment | Raw artifact | Processed / figure | Conclusion it supports |
|---|---|---|---|---|---|
| Order finding by QPE + continued fractions (Shor; Skosana-Tame) | `src/quantum_attacks/shor.py` (`order_finding_circuit`, `postprocess`) | L3-E1, E2 | `results/layer3/raw/shor_counts.json` | `results/layer3/processed/shor_ideal.csv`; phase-distribution figure | Shor's principle reproduces at the theoretical rate in ideal simulation |
| Compiled vs scalable modular multiplication (Skosana-Tame; Beauregard; Haner et al.) | `compiled` vs `generic` constructions | L3-E4 | same | `shor_resources.csv` | Toy circuits either use prior knowledge or scale exponentially |
| Noise sensitivity, TVD metric (Skosana-Tame) | `circuit_tools.depolarizing_model`, `total_variation` | L3-E3 | same | `shor_noise.csv`; noise figure | How fast the signal decays and why factoring rate overstates success |
| Amplitude amplification law (Brassard et al.) | `src/quantum_attacks/grover.py` | L3-E8 | `results/layer3/raw/grover_counts.json` | `grover_iterations.csv`; iteration figure | Oscillation and k_opt agree with sin^2((2k+1)theta) |
| Query complexity O(sqrt N) (Grover) | `classical_queries`, `optimal_iterations` | L3-E11 | - | `grover_queries.csv` | Query advantage is real in the model; says nothing about runtime |
| Grover cost for real ciphers (Mandal et al.) | none (literature only) | L3-E12 | - | `results/layer3/tables/literature_resource_estimates.csv` | AES-256 retains a large margin |
| RSA and ECC fault-tolerant costs (Gidney-Ekera; Roetteler et al.; Proos-Zalka) | none (literature only) | L3-E12 | - | same | Gap between toy and cryptographic scale |
