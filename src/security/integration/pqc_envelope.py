"""Sign-then-encrypt envelope for banking transactions, with classical, PQC and hybrid suites.

Research/reference implementation - not production cryptography. It exists to measure
the cost of swapping primitives inside one fixed workflow, not to be deployed.

Workflow (sender):
  serialize -> SHA-256 digest -> sign digest -> key establishment -> HKDF-SHA256 -> AES-256-GCM
Workflow (receiver, in this order, each step can reject):
  replay check -> key establishment -> AES-GCM decrypt (tag check) -> signature verify

Suites
  classical : ephemeral-static ECDH P-256 + ECDSA P-256
  pqc       : ML-KEM-768 encapsulation + ML-DSA-65 (or another signer)
  hybrid    : ECDH P-256 and ML-KEM-768 together + ECDSA P-256 and ML-DSA-65 together

Hybrid key derivation: key = HKDF-SHA256(ikm = ss_ecdh || ss_mlkem, salt = None,
info = b"qsfd-session" || suite || txn_id, length = 32). Both shared secrets feed the
KDF, so the session key stays secret if either component is unbroken. This is a simple
concatenation combiner, not a standardized one (e.g. X-Wing); see docs.

Associated data binds the AES-GCM ciphertext to the suite name and transaction id, so
moving a ciphertext to another envelope fails at the tag check.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from src.security.pqc.backends import Kem, Signer

SUITES = ("classical", "pqc", "hybrid")


class Rejected(Exception):
    """Raised by the receiver; `stage` names the first check that failed."""

    def __init__(self, stage: str, detail: str = ""):
        super().__init__(f"rejected at {stage}: {detail}")
        self.stage = stage


@dataclass
class Envelope:
    suite: str
    txn_id: str
    nonce: bytes
    ciphertext: bytes          # AES-GCM output, tag included
    ecdh_pub: bytes = b""      # sender ephemeral P-256 point (65 bytes uncompressed)
    kem_ct: bytes = b""        # ML-KEM ciphertext
    ecdsa_sig: bytes = b""
    pq_sig: bytes = b""

    def wire_bytes(self) -> int:
        """Bytes that would travel: everything except the suite label and txn id framing."""
        return len(self.nonce) + len(self.ciphertext) + len(self.ecdh_pub) + len(self.kem_ct) + len(self.ecdsa_sig) + len(self.pq_sig)


def _kdf(secrets: list[bytes], suite: str, txn_id: str) -> bytes:
    info = b"qsfd-session|" + suite.encode() + b"|" + txn_id.encode()
    return HKDF(hashes.SHA256(), 32, None, info).derive(b"".join(secrets))


def _aad(suite: str, txn_id: str) -> bytes:
    return suite.encode() + b"|" + txn_id.encode()


@dataclass
class Party:
    """Long-term keys for one sender/receiver pair. Public keys are assumed pre-distributed."""

    suite: str
    backend: str = "pqcrypto"
    kem_alg: str = "ML-KEM-768"
    sig_alg: str = "ML-DSA-65"
    seen: set = field(default_factory=set)

    def __post_init__(self):
        if self.suite not in SUITES:
            raise ValueError(self.suite)
        self.use_ec = self.suite in ("classical", "hybrid")
        self.use_pq = self.suite in ("pqc", "hybrid")
        if self.use_ec:
            self.ec_sign_sk = ec.generate_private_key(ec.SECP256R1())
            self.ec_dh_sk = ec.generate_private_key(ec.SECP256R1())
        if self.use_pq:
            self.kem = Kem(self.kem_alg, self.backend)
            self.kem_pk, self.kem_sk = self.kem.keygen()
            self.signer = Signer(self.sig_alg, self.backend)
            self.sig_pk, self.sig_sk = self.signer.keygen()

    # ---------------- sender ----------------
    def protect(self, txn_id: str, payload: bytes, timings: dict | None = None) -> Envelope:
        t = _Timer(timings)
        with t("hash"):
            digest = hashlib.sha256(_aad(self.suite, txn_id) + payload).digest()
        env = Envelope(self.suite, txn_id, b"", b"")
        with t("sign"):
            if self.use_ec:
                env.ecdsa_sig = self.ec_sign_sk.sign(digest, ec.ECDSA(hashes.SHA256()))
            if self.use_pq:
                env.pq_sig = self.signer.sign(self.sig_sk, digest)
        with t("key_establish_sender"):
            secrets = []
            if self.use_ec:
                eph = ec.generate_private_key(ec.SECP256R1())
                secrets.append(eph.exchange(ec.ECDH(), self.ec_dh_sk.public_key()))
                env.ecdh_pub = eph.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
            if self.use_pq:
                ss, env.kem_ct = self.kem.encaps(self.kem_pk)
                secrets.append(ss)
            key = _kdf(secrets, self.suite, txn_id)
        with t("encrypt"):
            env.nonce = os.urandom(12)
            env.ciphertext = AESGCM(key).encrypt(env.nonce, payload, _aad(self.suite, txn_id))
        return env

    # ---------------- receiver ----------------
    def unprotect(self, env: Envelope, timings: dict | None = None, check_replay: bool = True) -> bytes:
        t = _Timer(timings)
        if env.suite != self.suite:
            raise Rejected("suite", env.suite)
        with t("replay_check"):
            if check_replay:
                if env.txn_id in self.seen:  # transaction ids are single-use
                    raise Rejected("replay", env.txn_id)
        with t("key_establish_receiver"):
            secrets = []
            try:
                if self.use_ec:
                    pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), env.ecdh_pub)
                    secrets.append(self.ec_dh_sk.exchange(ec.ECDH(), pub))
                if self.use_pq:
                    secrets.append(self.kem.decaps(self.kem_sk, env.kem_ct))
            except Exception as exc:  # malformed point or ciphertext length
                raise Rejected("key_establishment", type(exc).__name__) from exc
            key = _kdf(secrets, self.suite, env.txn_id)
        with t("decrypt"):
            try:
                payload = AESGCM(key).decrypt(env.nonce, env.ciphertext, _aad(self.suite, env.txn_id))
            except (InvalidTag, ValueError) as exc:
                raise Rejected("aead_tag", type(exc).__name__) from exc
        with t("verify"):
            digest = hashlib.sha256(_aad(self.suite, env.txn_id) + payload).digest()
            if self.use_ec:
                try:
                    self.ec_sign_sk.public_key().verify(env.ecdsa_sig, digest, ec.ECDSA(hashes.SHA256()))
                except InvalidSignature as exc:
                    raise Rejected("signature_ecdsa") from exc
            if self.use_pq and not self.signer.verify(self.sig_pk, digest, env.pq_sig):
                raise Rejected("signature_pq")
        if check_replay:
            self.seen.add(env.txn_id)
        return payload


class _Timer:
    """Adds elapsed milliseconds per named stage into a dict (no-op when dict is None)."""

    def __init__(self, sink):
        self.sink = sink

    def __call__(self, name):
        return _Stage(self.sink, name)


class _Stage:
    def __init__(self, sink, name):
        self.sink, self.name = sink, name

    def __enter__(self):
        import time
        self.t0 = time.perf_counter_ns()

    def __exit__(self, *exc):
        import time
        if self.sink is not None:
            self.sink[self.name] = self.sink.get(self.name, 0.0) + (time.perf_counter_ns() - self.t0) / 1e6
        return False
