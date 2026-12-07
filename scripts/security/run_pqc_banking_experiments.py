"""End-to-end banking experiment, payload-size experiment and security-failure experiment.

Configurations (same workflow, only primitives/backends change):
  A_classical      ECDH P-256 + ECDSA P-256 + AES-256-GCM            (cryptography / OpenSSL)
  B_pqc_optimized  ML-KEM-768 + ML-DSA-65 + AES-256-GCM              (pqcrypto, compiled PQClean)
  C_pqc_reference  ML-KEM-768 + ML-DSA-65 + AES-256-GCM              (pure-Python reference)
  D_hybrid         ECDH+ML-KEM-768, ECDSA+ML-DSA-65, AES-256-GCM     (pqcrypto + OpenSSL)

Payload sizes are exact byte counts: small = one serialized transaction, medium = 4096 B,
large = 65536 B (a deterministic batch of transactions padded to size). Payload expansion is
wire_bytes / plaintext_bytes. Throughput is 1000 / median end-to-end ms (single thread,
in-memory transport, no network). Timings are wall clock (time.perf_counter_ns).

Outputs (results/pqc/):
  banking_raw.csv          one row per transaction and configuration (stage timings in ms)
  banking_summary.csv      per configuration x payload x stage statistics (bootstrap median CI)
  security_failures.csv    tamper / wrong-key / replay cases with the observed rejection stage
  banking_meta.json        environment and parameters
Usage: python scripts/security/run_pqc_banking_experiments.py [--n 200 --n-reference 100]
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.metadata as md
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402

from src.security.benchmarking.stats import summarize  # noqa: E402
from src.security.integration.pqc_envelope import Party, Rejected  # noqa: E402
from src.security.pqc.backends import detect_backends  # noqa: E402

OUT = ROOT / "results" / "pqc"
TX = ('{"amount":"1523.75","channel":"online_banking","currency":"INR","device_fingerprint":"a3f9c2e17b",'
      '"fraud_probability":0.12,"location":"Kolkata, IN","merchant_category":"5411",'
      '"receiver_account":"XXXX-XXXX-9981","sender_account":"XXXX-XXXX-1042",'
      '"timestamp":"2026-10-07T10:15:30Z","transaction_id":"TX-2026-000123"}').encode()


def payload(size_name: str) -> bytes:
    if size_name == "small":
        return TX
    target = {"medium": 4096, "large": 65536}[size_name]
    body = b"[" + b",".join([TX] * (target // (len(TX) + 1))) + b"]"
    return body + b" " * (target - len(body))  # JSON-tolerant whitespace pad to the exact size


CONFIGS = {
    "A_classical": dict(suite="classical"),
    "B_pqc_optimized": dict(suite="pqc", backend="pqcrypto"),
    "C_pqc_reference": dict(suite="pqc", backend="reference_python"),
    "D_hybrid": dict(suite="hybrid", backend="pqcrypto"),
}
STAGES = ["hash", "sign", "key_establish_sender", "encrypt", "replay_check", "key_establish_receiver", "decrypt", "verify"]


def one_transaction(party, i, data):
    t = {}
    t0 = time.perf_counter_ns()
    env = party.protect(f"T{i:07d}", data, t)
    out = party.unprotect(env, t)
    t["total_end_to_end"] = (time.perf_counter_ns() - t0) / 1e6
    assert out == data
    t["sender_total"] = t["hash"] + t["sign"] + t["key_establish_sender"] + t["encrypt"]
    t["receiver_total"] = t["replay_check"] + t["key_establish_receiver"] + t["decrypt"] + t["verify"]
    return t, env


def run_latency(n, n_ref, warm):
    """Configurations are interleaved round-robin within each payload size, so slow drift in
    machine state (frequency scaling, background load) affects every configuration alike.
    A first sequential version showed such drift; see docs/research/layer2/PQC_FINAL_RESULTS.md."""
    raw, summary = [], []
    counter = 0
    parties = {c: Party(**kw) for c, kw in CONFIGS.items()}
    reps = {c: (n_ref if kw.get("backend") == "reference_python" else n) for c, kw in CONFIGS.items()}
    for size in ("small", "medium", "large"):
        data = payload(size)
        by_cfg = {c: [] for c in CONFIGS}
        for c, party in parties.items():
            for _ in range(warm):
                counter += 1
                one_transaction(party, counter, data)
        for i in range(max(reps.values())):
            for c, party in parties.items():
                if i >= reps[c]:
                    continue
                counter += 1
                t, env = one_transaction(party, counter, data)
                by_cfg[c].append({"config": c, "payload": size, "iteration": i, "plaintext_bytes": len(data),
                                  "wire_bytes": env.wire_bytes(), **{k: round(v, 5) for k, v in t.items()}})
        for cname, rows in by_cfg.items():
            raw += rows
            wire = sorted(r["wire_bytes"] for r in rows)[len(rows) // 2]  # median; DER ECDSA length varies by 1-2 B
            for stage in STAGES + ["sender_total", "receiver_total", "total_end_to_end"]:
                s = summarize([r[stage] for r in rows])
                summary.append({"config": cname, "payload": size, "stage": stage, **s,
                                "plaintext_bytes": len(data), "wire_bytes": wire,
                                "overhead_bytes": wire - len(data), "payload_expansion": wire / len(data),
                                "throughput_tps": 1000.0 / s["median"] if stage == "total_end_to_end" else ""})
            med = [x for x in summary if x["config"] == cname and x["payload"] == size and x["stage"] == "total_end_to_end"][0]
            print(f"{cname:16s} {size:6s} n={reps[cname]:4d} median={med['median']:.3f} ms  wire={wire} B", flush=True)
    return raw, summary


def flip(b: bytes, i: int) -> bytes:
    ba = bytearray(b)
    ba[i % len(ba)] ^= 0x01
    return bytes(ba)


def run_failures():
    """Each case mutates one field (or key) and records where the receiver rejected it."""
    rows = []
    data = payload("small")
    for cname, kw in CONFIGS.items():
        party = Party(**kw)

        def case(name, expected, mutate=None, receiver=None, replay=False):
            env = party.protect(f"F-{cname}-{name}", data)
            if mutate:
                mutate(env)
            rx = receiver or party
            observed, accepted = "accepted", True
            try:
                if replay:
                    rx.unprotect(copy.deepcopy(env))
                rx.unprotect(env)
            except Rejected as r:
                observed, accepted = r.stage, False
            rows.append({"config": cname, "case": name, "expected_stage": expected, "observed_stage": observed,
                         "rejected": not accepted, "as_expected": observed == expected})

        case("baseline_untampered", "accepted")
        case("aead_ciphertext_bitflip", "aead_tag", lambda e: setattr(e, "ciphertext", flip(e.ciphertext, 0)))
        case("aead_tag_bitflip", "aead_tag", lambda e: setattr(e, "ciphertext", flip(e.ciphertext, -1)))
        case("nonce_bitflip", "aead_tag", lambda e: setattr(e, "nonce", flip(e.nonce, 0)))
        case("txn_id_changed", "aead_tag", lambda e: setattr(e, "txn_id", e.txn_id + "X"))
        case("replayed_envelope", "replay", replay=True)
        if party.use_pq:
            case("kem_ciphertext_bitflip", "aead_tag", lambda e: setattr(e, "kem_ct", flip(e.kem_ct, 5)))
            case("kem_ciphertext_truncated", "key_establishment", lambda e: setattr(e, "kem_ct", e.kem_ct[:-1]))
            case("pq_signature_bitflip", "signature_pq", lambda e: setattr(e, "pq_sig", flip(e.pq_sig, 9)))
            wrong = copy.copy(party)
            wrong.seen = set()
            wrong.kem_pk, wrong.kem_sk = party.kem.keygen()
            case("wrong_receiver_kem_key", "aead_tag", receiver=wrong)
            wrong2 = copy.copy(party)
            wrong2.seen = set()
            wrong2.sig_pk, _ = party.signer.keygen()
            case("wrong_sender_pq_verification_key", "signature_pq", receiver=wrong2)
        if party.use_ec:
            case("ecdh_point_corrupted", "key_establishment", lambda e: setattr(e, "ecdh_pub", b"\x04" + bytes(64)))
            case("ecdsa_signature_bitflip", "signature_ecdsa", lambda e: setattr(e, "ecdsa_sig", flip(e.ecdsa_sig, 12)))
            wrong3 = copy.copy(party)
            wrong3.seen = set()
            wrong3.ec_dh_sk = ec.generate_private_key(ec.SECP256R1())
            case("wrong_receiver_ecdh_key", "aead_tag", receiver=wrong3)
        print(f"failures {cname}: {sum(r['as_expected'] for r in rows if r['config'] == cname)}/"
              f"{sum(r['config'] == cname for r in rows)} as expected", flush=True)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n-reference", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fails = run_failures()
    write_csv(OUT / "security_failures.csv", fails)
    raw, summary = run_latency(a.n, a.n_reference, a.warmup)
    write_csv(OUT / "banking_raw.csv", raw)
    write_csv(OUT / "banking_summary.csv", summary)
    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(), "processor": platform.processor(), "python": sys.version.split()[0],
        "cryptography": md.version("cryptography"), "backends": detect_backends(),
        "n_per_config_payload": a.n, "n_reference": a.n_reference, "warmup": a.warmup,
        "payload_bytes": {s: len(payload(s)) for s in ("small", "medium", "large")},
        "timer": "time.perf_counter_ns", "transport": "in-memory, no network latency",
        "kdf": "HKDF-SHA256(ss_ecdh || ss_mlkem, salt=None, info='qsfd-session|suite|txn_id')",
        "label": "Research/reference implementation - not production cryptography",
        "n_failure_cases": len(fails), "n_failure_cases_as_expected": sum(r["as_expected"] for r in fails),
    }
    (OUT / "banking_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
