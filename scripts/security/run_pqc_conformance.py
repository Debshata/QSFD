"""Cross-backend interoperability and negative-path checks for the PQC layer.

Self-consistency (a backend agrees with itself) is not the same as standards
conformance. The strongest evidence available offline here is interoperability:
the pure-Python reference backend (kyber-py, dilithium-py, slh-dsa) and the
compiled PQClean-based backend (pqcrypto) were written independently, so keys,
ciphertexts and signatures that cross between them only work if both follow the
same FIPS 203/204/205 byte encodings. Official NIST/ACVP known-answer vectors
were not available offline and are NOT claimed.

Output: results/layer2/pqc_conformance.json (one record per check).
Usage:  python scripts/security/run_pqc_conformance.py [--trials 5]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.security.pqc.backends import DSA_ALGS, KEM_ALGS, SLH_ALGS, Kem, Signer, detect_backends  # noqa: E402

MSG = b'{"txn_id":"T-0001","amount":"125.40","currency":"INR"}'


def flip(b: bytes, i: int = 0) -> bytes:
    """Return a copy of b with one bit flipped at byte i."""
    ba = bytearray(b)
    ba[i % len(ba)] ^= 0x01
    return bytes(ba)


def kem_checks(alg, trials):
    ref, opt = Kem(alg, "reference_python"), Kem(alg, "pqcrypto")
    rows = []
    for name, gen, enc, dec in [
        ("ref_keygen->opt_encaps->ref_decaps", ref, opt, ref),
        ("opt_keygen->ref_encaps->opt_decaps", opt, ref, opt),
    ]:
        ok = 0
        for _ in range(trials):
            pk, sk = gen.keygen()
            ss, ct = enc.encaps(pk)
            ok += int(dec.decaps(sk, ct) == ss)
        rows.append({"alg": alg, "check": name, "trials": trials, "passed": ok})
    # implicit rejection: a modified ciphertext must yield a different secret, never an exception
    for be in (ref, opt):
        diff = 0
        for _ in range(trials):
            pk, sk = be.keygen()
            ss, ct = be.encaps(pk)
            diff += int(be.decaps(sk, flip(ct, 7)) != ss)
        rows.append({"alg": alg, "check": f"{be.backend}: tampered_ct_gives_different_secret", "trials": trials, "passed": diff})
    # wrong secret key
    pk, sk = opt.keygen()
    _, sk2 = opt.keygen()
    ss, ct = opt.encaps(pk)
    rows.append({"alg": alg, "check": "pqcrypto: wrong_sk_gives_different_secret", "trials": 1, "passed": int(opt.decaps(sk2, ct) != ss)})
    # malformed (truncated) ciphertext must be rejected with an error
    for be in (ref, opt):
        try:
            be.decaps(sk if be is opt else be.keygen()[1], ct[:-1])
            rejected = 0
        except Exception:  # noqa: BLE001
            rejected = 1
        rows.append({"alg": alg, "check": f"{be.backend}: truncated_ct_raises", "trials": 1, "passed": rejected})
    pk, sk = ref.keygen()
    ss, ct = ref.encaps(pk)
    rows.append({"alg": alg, "check": "size_match_ref_vs_opt", "trials": 1,
                 "passed": int((len(pk), len(sk), len(ct)) == tuple(map(len, opt.keygen())) + (len(opt.encaps(opt.keygen()[0])[1]),)),
                 "sizes": {"public_key": len(pk), "secret_key": len(sk), "ciphertext": len(ct), "shared_secret": len(ss)}})
    return rows


def _slh_bytes(signer, pk, sk):
    """Reference SLH-DSA keys are objects; convert to FIPS 205 byte strings."""
    return pk.pub.digest(), sk.sec.digest()


def dsa_checks(alg, trials):
    ref, opt = Signer(alg, "reference_python"), Signer(alg, "pqcrypto")
    rows = []
    slh = alg.startswith("SLH")

    # optimized sign -> reference verify
    ok = 0
    for _ in range(trials):
        pk, sk = opt.keygen()
        sig = opt.sign(sk, MSG)
        if slh:
            import slhdsa
            ok += int(bool(slhdsa.PublicKey.from_digest(pk, ref._m).verify_pure(MSG, sig)))
        else:
            ok += int(ref.verify(pk, MSG, sig))
    rows.append({"alg": alg, "check": "opt_sign->ref_verify", "trials": trials, "passed": ok})

    # reference sign -> optimized verify
    ok = 0
    for _ in range(trials):
        pk, sk = ref.keygen()
        sig = ref.sign(sk, MSG)
        pkb = _slh_bytes(ref, pk, sk)[0] if slh else pk
        ok += int(opt.verify(pkb, MSG, sig))
    rows.append({"alg": alg, "check": "ref_sign->opt_verify", "trials": trials, "passed": ok})

    # negative paths on the optimized backend (and reference for ML-DSA)
    pk, sk = opt.keygen()
    pk2, _ = opt.keygen()
    sig = opt.sign(sk, MSG)
    rows += [
        {"alg": alg, "check": "pqcrypto: modified_message_rejected", "trials": 1, "passed": int(not opt.verify(pk, flip(MSG, 3), sig))},
        {"alg": alg, "check": "pqcrypto: modified_signature_rejected", "trials": 1, "passed": int(not opt.verify(pk, MSG, flip(sig, 11)))},
        {"alg": alg, "check": "pqcrypto: wrong_public_key_rejected", "trials": 1, "passed": int(not opt.verify(pk2, MSG, sig))},
        {"alg": alg, "check": "pqcrypto: truncated_signature_rejected", "trials": 1, "passed": int(not opt.verify(pk, MSG, sig[:-1]))},
    ]
    if not slh:
        rpk, rsk = ref.keygen()
        rsig = ref.sign(rsk, MSG)
        rows += [
            {"alg": alg, "check": "reference: modified_signature_rejected", "trials": 1, "passed": int(not ref.verify(rpk, MSG, flip(rsig, 11)))},
            {"alg": alg, "check": "reference: modified_message_rejected", "trials": 1, "passed": int(not ref.verify(rpk, flip(MSG, 3), rsig))},
        ]
    rows.append({"alg": alg, "check": "sizes", "trials": 1, "passed": 1,
                 "sizes": {"public_key": len(pk), "secret_key": len(sk), "signature": len(sig)}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--slh-trials", type=int, default=1, help="SLH-DSA reference signing is slow (seconds per signature)")
    ap.add_argument("--out", default=str(ROOT / "results/layer2/pqc_conformance.json"))
    a = ap.parse_args()
    rows = []
    for alg in KEM_ALGS:
        rows += kem_checks(alg, a.trials)
        print("done", alg, flush=True)
    for alg in DSA_ALGS:
        rows += dsa_checks(alg, a.trials)
        print("done", alg, flush=True)
    for alg in SLH_ALGS:
        rows += dsa_checks(alg, a.slh_trials)
        print("done", alg, flush=True)
    failed = [r for r in rows if r["passed"] != r["trials"]]
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "backends": detect_backends(),
        "kat_vectors": "not available offline; conformance evidence is cross-backend interoperability only",
        "n_checks": len(rows), "n_failed": len(failed), "checks": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{len(rows)} checks, {len(failed)} failed -> {a.out}")
    for r in failed:
        print("FAILED", r)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
