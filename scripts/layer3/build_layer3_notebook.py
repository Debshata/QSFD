"""Builds research/layer3/Layer_3_Quantum_Attack_Analysis.ipynb from src/quantum_attacks and results/layer3.

The notebook re-runs only small, fast demonstrations live; the full experiment grids are loaded from
results/layer3 (produced by scripts/layer3/run_*_experiments.py). Hardware cells are optional and off.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/layer3/Layer_3_Quantum_Attack_Analysis.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# QSFD Layer 3: Small-Scale Shor and Grover Quantum Attack Analysis

**Research question (RQ-L3).** What do experimentally implementable small-scale Shor and Grover algorithms
demonstrate about the theoretical quantum threat to contemporary public-key and symmetric cryptography, and
what circuit-resource, noise and hardware limitations prevent these demonstrations from constituting practical
cryptographic attacks?

**What this notebook is not.** Nothing here breaks RSA, ECC or AES. Factoring 15 and searching 2^n <= 64 items are
textbook demonstrations; the cryptographic conclusions come from published resource estimates, labelled as such.
""")

md("## 1. Setup and environment")
code("""
import sys, json, platform
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "src" / "quantum_attacks").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, qiskit, qiskit_aer
from IPython.display import Image, display
from src.quantum_attacks import shor as S, grover as G, circuit_tools as T
L3 = ROOT / "results" / "layer3"
print("python", platform.python_version(), "| qiskit", qiskit.__version__, "| aer", qiskit_aer.__version__)
""")

md("""
## 2. Scope and claim discipline
- Shor: N = 15 (all six admissible bases) and N = 21 (a = 2, generic construction only).
- Grover: n = 2..6 search qubits, single marked item, three different marked states.
- Every measured number comes from `results/layer3`; every RSA/ECC/AES cost number is a literature estimate.
- The fraud score (Layer 1) is independent of cryptographic quantum risk and is not used here.
""")

md("""
## 3. Audit of earlier Layer 3 claims
See `docs/audits/LAYER3_IMPLEMENTATION_AUDIT.md`. Summary: the historical 2-qubit Grover hardware result
(ideal 1.000, noisy Aer 0.9678, ibm_marrakesh 0.9460) is verified against stored job files and is kept unchanged.
The earlier statement "Shor not implemented" was true before this work and is superseded by `src/quantum_attacks/shor.py`.
""")

md("## 4. Shor: the classical reduction (no quantum yet)")
code("""
n = 15
for a in range(2, 15):
    g, shortcut = S.check_base(a, n)
    r = S.multiplicative_order(a, n) if g == 1 else None
    res = S.factors_from_order(a, r, n) if r else None
    print(f"a={a:2d} gcd={g} order={r} ->", "classical shortcut" if shortcut else res)
""")

md("""
## 5. Shor: order-finding circuit, compiled versus generic
The **compiled** circuit hard-wires the modular multipliers for N = 15 as SWAP/X networks and skips controlled
powers a^(2^j) that equal 1 mod 15. That skip uses knowledge of the order, which is exactly what a real attack lacks,
so it is a demonstration device. The **generic** circuit builds each controlled multiplier as a permutation unitary
with no such knowledge; its cost grows exponentially with register size and it is not scalable either.
Factors are never hard-coded: they come out of continued fractions and gcds on measured bitstrings.
""")
code("""
for cons in ("compiled", "generic"):
    qc = S.order_finding_circuit(2, 15, construction=cons)
    m = T.metrics(T.generic_transpile(qc))
    print(f"{cons:9s} qubits={m['num_qubits']} depth={m['depth']} 2q-gates={m['two_qubit_gates']}")
S.order_finding_circuit(2, 15, construction="compiled").draw("text", fold=120)
""")

md("## 6. Shor: live ideal run and post-processing of each outcome")
code("""
qc = S.order_finding_circuit(7, 15, construction="compiled")
counts = T.run_counts(T.generic_transpile(qc), shots=2048, seed=11)
for bits, c in sorted(counts.items(), key=lambda kv: -kv[1]):
    o = S.postprocess(int(bits, 2), 8, 7, 15, S.multiplicative_order(7, 15))
    print(bits, c, "phase", round(o.phase, 4), "r", o.candidate_order, "->", o.factors or o.reason)
print(S.summarize_counts(counts, 8, 7, 15))
""")

md("## 7. Shor L3-E1/E2: ideal results over 10 seeds (loaded)")
code("""
ideal = pd.read_csv(L3 / "processed" / "shor_ideal.csv")
ideal
""")
code("display(Image(str(L3 / 'figures' / 'shor_phase_distribution.png')))")

md("""
**Reading the factor rate.** For N = 15 the ideal order-recovery rate is 0.5 and so is the factoring rate.
A uniformly random 8-bit register would still factor 15 about 8.6% (a = 2) to 16% (a = 4) of the time, because
multiples of the order also split 15. So factor rate alone overstates what the quantum part did; we report it next to
the uniform baseline and the distance to the exact distribution.
""")

md("## 8. Shor L3-E3: noise sweep (loaded)")
code("""
noise = pd.read_csv(L3 / "processed" / "shor_noise.csv")
noise
""")
code("display(Image(str(L3 / 'figures' / 'shor_noise.png')))")

md("## 9. Shor L3-E4: measured circuit resources (loaded)")
code("pd.read_csv(L3 / 'processed' / 'shor_resources.csv')")

md("""
## 10. Shor L3-E5: hardware decision
No new QPU job was submitted. Under the FakeMarrakesh noise model the compiled N = 15 circuit (~350 two-qubit gates
after device routing) still factors well above the uniform baseline, but it does so with a circuit that embeds the
order, and small-N hardware factoring of 15 is already well documented in the literature. A hardware run would add a
data point about this device, not about RSA, so it fails the cost discipline. Rationale is in `LAYER3_FINAL_RESULTS.md`.
""")

md("## 11. Grover: oracle and diffusion construction")
code("""
for n, marked in ((3, "101"), (4, "0110")):
    assert G.oracle_marks_only(n, marked)
    print(n, marked, "oracle flips only the marked state; k_opt =", G.optimal_iterations(n),
          "p_ideal =", round(G.theoretical_success(n, G.optimal_iterations(n)), 4))
G.grover_circuit(3, "101", 2).draw("text", fold=120)
""")

md("## 12. Grover L3-E6: historical 2-qubit circuit (reproduced, hardware result unchanged)")
code("""
hist = pd.read_csv(L3 / "processed" / "grover_historical.csv")
display(hist)
display(Image(str(L3 / 'figures' / 'grover_historical_comparison.png')))
""")

md("## 13. Grover L3-E8: iteration sweep (zero, below, at, above optimal)")
code("""
it = pd.read_csv(L3 / "processed" / "grover_iterations.csv")
display(it.groupby(["n", "k"])[["success_pooled", "theory_success"]].mean().round(4))
display(Image(str(L3 / 'figures' / 'grover_iterations.png')))
""")

md("## 14. Grover L3-E7/E9: noisy scaling with n")
code("""
sc = pd.read_csv(L3 / "processed" / "grover_scaling.csv")
display(sc.assign(noise=sc.noise_model + " " + sc.p2.astype(str)).pivot_table(index="n", columns="noise", values="success_pooled", aggfunc="mean").round(4))
display(Image(str(L3 / 'figures' / 'grover_noise_scaling.png')))
""")

md("## 15. Grover L3-E10: hardware decision")
md("""
No new QPU job. The 2-qubit hardware point already exists (0.9460). Simulation with the device noise model shows the
amplification is close to random guessing by n = 5 to 6, so a larger hardware run would mostly measure noise.
""")

md("## 16. Grover L3-E11: oracle-query complexity (not wall-clock time)")
code("""
q = pd.read_csv(L3 / "processed" / "grover_queries.csv")
display(q)
display(Image(str(L3 / 'figures' / 'grover_oracle_queries.png')))
""")

md("## 17. L3-E12: toy circuits versus literature resource estimates")
code("""
display(pd.read_csv(L3 / "tables" / "literature_resource_estimates.csv"))
display(pd.read_csv(L3 / "tables" / "toy_vs_literature_resources.csv"))
display(Image(str(L3 / 'figures' / 'toy_vs_literature_resources.png')))
""")

md("""
## 18. AES-256 under Grover
Grover reduces brute-force key search for a 256-bit key from about 2^256 to about 2^128 oracle calls, each call being a
full reversible AES evaluation, and the calls are sequential: parallelising over P machines only gives a sqrt(P) gain.
Published circuit estimates (see the literature table) put a single AES-256 Grover attack far beyond any foreseeable
machine. Layer 2's AES-256-GCM therefore keeps a large margin; the action item is ensuring key exchange uses ML-KEM.
""")

md("## 19. L3-E13: threat matrix for the Layer 2 primitives")
code("pd.read_csv(L3 / 'tables' / 'quantum_threat_matrix.csv')")

md("""
## 20. Optional hardware cells (disabled)
Set `RUN_HARDWARE = True` only with a saved IBM Quantum account and a scientific reason. The notebook never reads or
prints credentials. Left off by default so the notebook runs without a token.
""")
code("""
RUN_HARDWARE = False
if RUN_HARDWARE:
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from qiskit.transpiler import generate_preset_pass_manager
    service = QiskitRuntimeService()
    backend = service.least_busy(operational=True, simulator=False)
    isa = generate_preset_pass_manager(backend=backend, optimization_level=3).run(G.grover_circuit(2, "11", 1))
    print(SamplerV2(mode=backend).run([isa], shots=1024).job_id())
else:
    print("hardware cells skipped")
""")

md("""
## 21. Conclusions (answers to RQ-L3)
- **Demonstrated:** the full Shor pipeline (QPE, continued fractions, order validation, gcds) recovers 3 x 5 from
  measured data at the theoretical rate in ideal simulation; Grover amplification follows sin^2((2k+1)theta) for n = 2..5,
  including the overshoot past k_opt.
- **Not demonstrated:** any attack on cryptographic key sizes. The N = 15 compiled circuit uses order knowledge; the
  generic circuit grows exponentially (1.9k CX for N = 15, 40k CX for N = 21). For N = 15 the factoring signal is
  surprisingly noise-tolerant (about 0.35 at p2 = 0.01 for both constructions, uniform baseline 0.086) because the
  target distribution has only four peaks; this says little about large N, where the order r and hence the number of output peaks can be of order N.
  Grover amplification, whose circuit grows with n, is near random guessing by n = 6 under device-level noise.
- **Gap:** literature estimates for RSA-2048 need ~10^3 to 10^4 logical qubits and ~10^9 to 10^10 Toffoli gates, millions
  of physical qubits, versus a 12-qubit, 230-CX toy circuit here.
- **Implication for QSFD:** RSA/ECDH/ECDSA are the primitives Shor threatens (harvest-now-decrypt-later), which is why
  Layer 2 uses ML-KEM and ML-DSA; AES-256 remains adequate under Grover.
Full discussion: `docs/research/layer3/LAYER3_FINAL_RESULTS.md`.
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT)
