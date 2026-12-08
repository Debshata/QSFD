# Layer 3 Final Audit

Date: 2026-12-08. Scope: small-scale Shor and Grover implementation, experiments L3-E1..E13, notebook, docs.

## Gates
| Gate | Result |
|---|---|
| `python -m pytest -q` | 348 passed, 0 failed, 0 skipped (48 of them in `tests/test_layer3_quantum_attacks.py`) |
| Notebook `research/layer3/Layer_3_Quantum_Attack_Analysis.ipynb` | Executed top to bottom, 17 code cells, 0 errors, no IBM token required |
| Secret scan of staged files | No tokens, keys, `.env` or credential files staged |
| Historical artifacts | `results/ibm_quantum/`, `results/layer1/`, `results/layer2/`, `results/pqc/` untouched |
| New QPU jobs | None (L3-E5 and L3-E10 decisions documented in LAYER3_FINAL_RESULTS.md) |

## Integrity checks
- Factors are never hard-coded: `shor.py` derives them from measured bitstrings through continued fractions and gcds; tests
  check failure reasons (`order_invalid`, `order_odd`, `trivial_root`) as well as success.
- The compiled N = 15 construction is disclosed as using order knowledge in the module docstring, the notebook, the README
  and the results document. Its multiplier is correct on residues 1..14 only (documented; harmless for the reachable orbit).
- Generic construction verified equal to the compiled one on the reachable residues (tests).
- Grover oracle verified to flip only the marked state for every tested marked string; historical circuit verified equal to
  the generic oracle.
- Factor rates are always shown next to the uniform-random baseline and TVD.
- Literature numbers carry `source_type = literature`; measured numbers carry `QSFD measurement`.

## Deviations and negative / unexpected results (kept)
- Noisy Shor uses one density-matrix evolution per configuration with shots split into seed blocks (protocol deviation, recorded).
- Generic Shor under FakeMarrakesh noise not simulated (19 active qubits after routing exceed density-matrix memory); marked in CSV.
- N = 15 Shor is far more noise-tolerant than its gate count suggests and nearly construction-independent; explained as an
  N = 15 artefact, not generalised.
- Grover ideal success at k_opt is 0.946 for n = 3 (theory 0.945), i.e. k_opt does not give certainty; reported as is.

## Claims checked against prohibited list
No document claims QSFD broke RSA-3072, ECC P-256 or AES-256, demonstrated practical cryptanalysis or quantum advantage,
or that present IBM hardware can attack banking cryptography. Stale "Shor not implemented" / "Layer 3 not implemented"
lines in README were updated; historical reports under `reports/` were not edited.

## Out of scope (not done, by design)
E91/B92 and other protocols, MITM/replay/adversarial-ML simulations, hardware runs, Layer 1 retraining, PQC re-runs.
