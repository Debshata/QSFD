"""PQC validation cells for Notebook 2: conformance, bootstrap speedups, the banking envelope,
payload-size, throughput and security-failure experiments. Imported by build_notebook_2.py.
Every result cell loads a saved artifact; only the short envelope demo runs live (milliseconds)."""


def add(md, code):
    md(r"""
## 35d. PQC Validation: Conformance, Banking Workflow and Failure Experiments

**Research question.** What computational, communication and integration overhead arises when standardized
post-quantum mechanisms are introduced into a banking-transaction security workflow, and how strongly do the
measured costs depend on the implementation backend?

*Research/reference implementation, not production cryptography.*

| Role | Primary parameter set | Standard |
|---|---|---|
| KEM | ML-KEM-768 (also 512, 1024) | FIPS 203 |
| Signature | ML-DSA-65 (also 44, 87) | FIPS 204 |
| Hash-based signature | SLH-DSA-SHA2-128s (also 128f) | FIPS 205 |

Code: `src/security/pqc/backends.py` (backends), `src/security/integration/pqc_envelope.py` (workflow),
`scripts/security/run_pqc_conformance.py`, `scripts/security/analyze_pqc_backends.py`,
`scripts/security/run_pqc_banking_experiments.py`. Full write-up: `docs/research/layer2/PQC_FINAL_RESULTS.md`.
""")

    md(r"""
### 35d.1 Cross-backend interoperability (conformance evidence)

Self-consistency (a backend agrees with itself) is not standards conformance. The two backends were written
independently, so keys, ciphertexts and signatures crossing between them only work if both follow the same
FIPS byte encodings. NIST/ACVP known-answer vectors were not available offline and are **not** claimed.
""")

    code("""
RESULTS_PQC = ROOT / "results" / "pqc"
conf = json.load(open(RESULTS_L2 / "pqc_conformance.json"))
print(f"{conf['n_checks']} checks, {conf['n_failed']} failed  |  KAT: {conf['kat_vectors']}")
conf_df = pd.DataFrame(conf["checks"]).drop(columns=["sizes"], errors="ignore")
conf_df["ok"] = conf_df["passed"] == conf_df["trials"]
conf_df.pivot_table(index="alg", values="ok", aggfunc=["sum", "count"])
""")

    code("""
conf_df[conf_df["check"].str.contains("->")][["alg", "check", "trials", "passed"]]
""")

    md(r"""
### 35d.2 Reference vs. optimized speedups with bootstrap confidence intervals

The raw October timings (`results/layer2/pqcrypto_raw.csv`) were re-analysed, not re-measured.
Speedup = reference median / optimized median; the 95% CI comes from independently bootstrapping each sample.
""")

    code("""
sp = pd.read_csv(RESULTS_PQC / "backend_speedup.csv")
print(f"speedup range {sp.speedup.min():.1f}x - {sp.speedup.max():.1f}x over {len(sp)} operations")
sp[["algorithm", "operation", "n_reference", "n_optimized", "reference_median_ms", "optimized_median_ms",
    "speedup", "speedup_ci95_low", "speedup_ci95_high", "small_n_warning"]].round(3)
""")

    code("""
sub = sp[sp.operation.isin(["keygen", "encaps", "decaps", "sign", "verify"])].copy()
sub["label"] = sub.algorithm + " " + sub.operation
sub = sub.sort_values("speedup")
fig, ax = plt.subplots(figsize=(8, 7))
err = [sub.speedup - sub.speedup_ci95_low, sub.speedup_ci95_high - sub.speedup]
ax.barh(sub.label, sub.speedup, xerr=err, color="#4C72B0", capsize=2)
ax.set_xscale("log")
ax.set_xlabel("Speedup = reference median / pqcrypto median (log scale, 95% bootstrap CI)")
ax.set_title("Implementation-backend speedup per PQC operation")
plt.tight_layout()
plt.savefig(ROOT / "artifacts" / "figures" / "layer2" / "pqc_speedup_bootstrap.png", bbox_inches="tight")
plt.show()
""")

    md(r"""
Lattice keygen, encapsulation, decapsulation and verification gain about 50-60x from compilation; ML-DSA
signing gains only about 4-5x and SLH-DSA about 3-9x. ML-DSA signing also has the widest spread, consistent with
the rejection-sampling loop of Dilithium (expected 4-7 iterations). SLH-DSA reference cells rest on n = 3.
""")

    md(r"""
### 35d.3 The banking envelope

Sender: serialize -> SHA-256 -> sign -> key establishment -> HKDF-SHA256 -> AES-256-GCM.
Receiver: replay check -> key establishment -> AES-GCM tag check -> signature verification. Each receiver step
can reject, and the rejection names the step.

| Config | Key establishment | Signature | Backend |
|---|---|---|---|
| A classical | ephemeral ECDH P-256 | ECDSA P-256 | OpenSSL (`cryptography`) |
| B PQC optimized | ML-KEM-768 | ML-DSA-65 | pqcrypto |
| C PQC reference | ML-KEM-768 | ML-DSA-65 | pure Python |
| D hybrid | ECDH P-256 + ML-KEM-768 | ECDSA P-256 + ML-DSA-65 | pqcrypto + OpenSSL |

Hybrid key: `HKDF-SHA256(ss_ECDH || ss_ML-KEM, salt=None, info="qsfd-session|suite|txn_id")`, a simple
concatenation combiner (not a standardized construction such as X-Wing). A short live demonstration follows.
""")

    code("""
import sys
sys.path.insert(0, str(ROOT))
from src.security.integration.pqc_envelope import Party, Rejected

demo_tx = b'{"transaction_id":"TX-DEMO-1","amount":"1523.75","currency":"INR"}'
for suite in ["classical", "pqc", "hybrid"]:
    p = Party(suite)
    env = p.protect("TX-DEMO-1", demo_tx)
    assert p.unprotect(env) == demo_tx
    print(f"{suite:9s} round trip ok | wire {env.wire_bytes():5d} B for {len(demo_tx)} B plaintext "
          f"(KEM ct {len(env.kem_ct)} B, PQ sig {len(env.pq_sig)} B, ECDSA sig {len(env.ecdsa_sig)} B)")
    try:
        p.unprotect(env)
    except Rejected as r:
        print(f"{'':9s} replaying the same envelope -> rejected at '{r.stage}'")
""")

    md(r"""
### 35d.4 End-to-end latency, throughput and backend dependence

Configurations were interleaved round-robin, n = 200 per configuration and payload (C: 100), 5 warm-ups,
in-memory transport (no network). A first sequential run showed machine-state drift and is archived in
`results/pqc/archive_sequential_run/`; it is not used here.
""")

    code("""
bs = pd.read_csv(RESULTS_PQC / "banking_summary.csv")
tot = bs[bs.stage == "total_end_to_end"].copy()
base = tot[tot.config == "A_classical"].set_index("payload")["median"]
tot["ratio_to_A"] = tot.apply(lambda r: r["median"] / base[r["payload"]], axis=1)
tot[["config", "payload", "n", "median", "median_ci95_low", "median_ci95_high", "p95",
     "throughput_tps", "ratio_to_A"]].round(3)
""")

    code("""
small = tot[tot.payload == "small"].set_index("config")["median"]
print(f"Backend dependence  C / B = {small['C_pqc_reference'] / small['B_pqc_optimized']:.1f}x")
print(f"Hybrid over PQC     D / B = {small['D_hybrid'] / small['B_pqc_optimized']:.2f}x")
print(f"PQC over classical  B / A = {small['B_pqc_optimized'] / small['A_classical']:.0f}x")
""")

    code("""
stages = ["sign", "key_establish_sender", "encrypt", "key_establish_receiver", "decrypt", "verify"]
st_small = bs[(bs.payload == "small") & bs.stage.isin(stages)].pivot(index="config", columns="stage", values="median")[stages]
fig, ax = plt.subplots(figsize=(8, 4.5))
left = None
for s in stages:
    ax.barh(st_small.index, st_small[s], left=left, label=s)
    left = st_small[s] if left is None else left + st_small[s]
ax.set_xscale("log")
ax.set_xlabel("Median ms per stage, stacked (log scale), 314-byte transaction")
ax.set_title("Where the end-to-end time goes")
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(ROOT / "artifacts" / "figures" / "layer2" / "pqc_banking_stage_breakdown.png", bbox_inches="tight")
plt.show()
st_small.round(4)
""")

    md(r"""
Signing dominates the PQC configurations (about 95% of B's time). ML-KEM-768 encapsulation plus HKDF costs about the
same as ephemeral ECDH, and AES-256-GCM is negligible in every configuration.

**Machine-state caveat.** A spot check (`results/pqc/machine_state_spotcheck.json`) found this machine about 2.9x
slower on the re-run date than in October for identical primitives. Absolute milliseconds are machine-state
dependent; the ratios above are the comparable quantity and agree with the October run (B/A 34x, C/B 7.2x, D/B 1.04).
""")

    code("""
print(json.dumps(json.load(open(RESULTS_PQC / "machine_state_spotcheck.json")), indent=1))
""")

    md(r"""
### 35d.5 Communication overhead and payload size

Payload expansion = wire bytes / plaintext bytes (the denominator is the plaintext). Payloads: one 314-byte
transaction, 4096 bytes and 65536 bytes.
""")

    code("""
sz = tot[["config", "payload", "plaintext_bytes", "wire_bytes", "overhead_bytes", "payload_expansion"]].copy()
display(sz.pivot(index="config", columns="payload", values="payload_expansion")[["small", "medium", "large"]].round(3))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for cfg, g in tot.groupby("config"):
    g = g.set_index("payload").loc[["small", "medium", "large"]]
    axes[0].plot(g.plaintext_bytes, g.payload_expansion, marker="o", label=cfg)
    axes[1].plot(g.plaintext_bytes, g["median"], marker="o", label=cfg)
for ax in axes:
    ax.set_xscale("log"); ax.set_xlabel("Plaintext bytes (log)")
axes[0].set_yscale("log"); axes[0].set_ylabel("Payload expansion (log)"); axes[0].set_title("Fixed ~4.4 KB PQC overhead")
axes[1].set_yscale("log"); axes[1].set_ylabel("Median end-to-end ms (log)"); axes[1].set_title("Latency vs. payload size")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(ROOT / "artifacts" / "figures" / "layer2" / "pqc_payload_size.png", bbox_inches="tight")
plt.show()
""")

    md(r"""
PQC adds a fixed 4425 bytes (1088 B ML-KEM-768 ciphertext + 3309 B ML-DSA-65 signature + 28 B nonce and tag);
the hybrid adds 136 bytes more. That fixed cost makes a single transaction about 15x larger but a 64 KB batch only
1.07x larger. Latency barely changes with payload size because signing a fixed-size digest dominates.
""")

    md(r"""
### 35d.6 Security failure experiment

Each case mutates one field or swaps one key, and records where the receiver rejected it.
""")

    code("""
fails = pd.read_csv(RESULTS_PQC / "security_failures.csv")
print(f"{int(fails.as_expected.sum())}/{len(fails)} cases behaved as expected")
fails.pivot_table(index="case", columns="config", values="observed_stage", aggfunc="first").fillna("-")
""")

    md(r"""
Tampered AES-GCM fields and a changed transaction id fail the tag check. A flipped ML-KEM ciphertext triggers
implicit rejection (a different, wrong secret), which then also fails the tag check. Truncated KEM ciphertexts and
invalid ECDH points fail at key establishment. Signature flips and wrong verification keys fail at verification, and
a replayed envelope fails the replay check. In the hybrid, swapping only the ML-KEM key still fails: the session key
depends on both secrets.

**What is not claimed:** no production readiness, no constant-time or side-channel guarantees, no liboqs numbers,
no KAT-level conformance, no TLS/KEMTLS handshake, no network measurements.
""")
