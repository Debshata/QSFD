# Layer 3 experiment protocol

Written 2026-12-08, before the final runs, after small pilot runs used only to check that the code works.
Pilot observations that shaped this protocol are listed at the end.

**RQ-L3.** What do experimentally implementable small-scale Shor and Grover algorithms demonstrate about the
theoretical quantum threat to contemporary public-key and symmetric cryptography, and what circuit-resource,
noise and hardware limitations prevent these demonstrations from constituting practical cryptographic attacks?

## Hypotheses (stated before final runs; any may be rejected)

- H1. Ideal order finding for N = 15 recovers the order at the theoretical rate (fraction of eigenphases s/r with
  gcd(s, r) = 1, i.e. 0.5 for r = 2 and r = 4).
- H2. Under increasing depolarizing noise, Shor's output distribution moves towards noise and the factoring rate
  falls towards the uniform-random post-processing baseline.
- H3. The generic (no prior knowledge) order-finding circuit needs far more two-qubit gates than the compiled N = 15
  circuit, and its resource count grows steeply from N = 15 to N = 21.
- H4. Ideal Grover success follows sin^2((2k+1)theta), including the decline past the optimal iteration count.
- H5. Under a fixed noise model, Grover success at the optimal iteration count falls with search-space size as the
  transpiled two-qubit gate count grows, and approaches the random-guess rate 1/N.

## Experiments

| ID | Experiment | Treatment | Repetitions | Primary metric |
|---|---|---|---|---|
| L3-E1 | Shor ideal order finding, N = 15 | compiled and generic circuits; a in {2, 4, 7, 8, 11, 13} | 10 seeds x 2048 shots | order-recovery and factoring rate |
| L3-E2 | Shor repeated ideal success rate | as E1; also generic N = 21, a = 2 | 10 seeds x 2048 shots | mean, SD across seeds; Wilson 95% CI on pooled shots |
| L3-E3 | Shor controlled noise | a = 2; p2 in {0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05}, p1 = p2/10, readout = p2; plus FakeMarrakesh backend-derived noise | 10 seeds x 2048 shots | factoring rate, order rate, total variation distance (TVD) to the exact ideal distribution |
| L3-E4 | Shor circuit resources | compiled N = 15; generic N = 15, 21 | deterministic (fixed transpiler seed) | qubits, depth, two-qubit depth, two-qubit gates (all-to-all and FakeMarrakesh) |
| L3-E5 | Shor hardware | only if E3/E4 show the circuit could produce a distinguishable signal on hardware | - | decided after E3/E4 |
| L3-E6 | Grover historical 2-qubit reproduction | historical circuit, marked 11: ideal, FakeMarrakesh noise; compare with stored hardware counts | 5 seeds x 2048 shots | success probability |
| L3-E7 | Grover search-space scaling | n = 2..6 at the optimal k; 3 marked states per n | 5 seeds x 2048 shots | success probability, resources |
| L3-E8 | Grover iteration sweep | n = 2..5, k = 0 .. 2 k_opt + 1 | 5 seeds x 2048 shots | measured vs sin^2((2k+1)theta) |
| L3-E9 | Grover controlled noise scaling | n = 2..6, k_opt, same p2 grid as E3 plus FakeMarrakesh | 5 seeds x 2048 shots | success, success / ideal, success vs 1/N |
| L3-E10 | Grover hardware | only if it answers a question E9 cannot | - | decided after E9 |
| L3-E11 | Classical vs Grover oracle queries | n = 2..6 | analytic + measured success | queries per success |
| L3-E12 | RSA/ECC/AES literature resource comparison | literature values only, labelled as such | - | ratio toy / literature |
| L3-E13 | Layer 2 quantum threat matrix | - | - | qualitative, evidence-linked |

## Fixed choices

- Simulator: Qiskit Aer, seeds 1..10 (Shor) and 1..5 (Grover); transpiler seed 7, optimization level 1,
  basis {cx, rz, sx, x}, all-to-all connectivity for the controlled-noise grid.
- Backend-derived noise: `AerSimulator.from_backend(FakeMarrakesh())` with transpilation to that backend
  (optimization level 3) - the same device family as the historical hardware jobs.
- Intervals: Wilson score 95% interval for pooled binomial rates; mean and SD across seeds.
- Shor baselines: (i) theoretical ideal rate, (ii) **uniform-random baseline**: the factoring rate obtained by
  post-processing every phase-register value with equal weight.
- Grover baseline: random guess 1/N; classical queries N - 1 (worst) and (N + 1)/2 (expected).
- No significance testing is used to decide anything; results are reported with intervals.
- Hardware only after simulation, and only if the simulation predicts a signal distinguishable from noise.

## Deviation recorded during the run

- Noisy Shor runs (L3-E3) were first started with per-seed trajectory simulation and stopped after two noise
  levels because the generic circuit would have taken hours per level. They were restarted with Aer's
  density-matrix method: one noisy evolution per configuration, 10 x 2048 shots drawn with per-shot memory and
  split into 10 equal blocks reported as "seeds". This changes run time only, not the noise model or the
  statistics. Ideal runs and all Grover runs keep independent simulator seeds.

## Pilot observations (non-final runs)

- Ideal order recovery for N = 15 was about 0.5 for both circuits, as theory predicts.
- Uniformly random phase-register values already factor 15 in 8.6% (a = 2) to 16% (a = 4) of shots, because
  non-minimal multiples of the order also split N. A factoring rate must be read against this baseline.
- The generic circuit (about 1.9k CX) kept a high factoring rate under noise that should decohere it, so TVD to the
  ideal distribution is added as a metric that does not depend on post-processing luck.

- Recorded after the run: generic Shor under FakeMarrakesh noise was not simulated; routing placed it on 19 active qubits, beyond density-matrix memory. The CSV row says so; no substitute method was used.
