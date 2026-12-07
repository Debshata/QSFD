"""Behaviour of the sign-then-encrypt banking envelope and PQC cross-backend interoperability."""
import copy

import pytest

from src.security.integration.pqc_envelope import Party, Rejected
from src.security.pqc.backends import Kem, Signer

MSG = b'{"txn_id":"T1","amount":"10.00"}'


def flip(b, i=0):
    ba = bytearray(b)
    ba[i % len(ba)] ^= 1
    return bytes(ba)


@pytest.fixture(scope="module", params=["classical", "pqc", "hybrid"])
def party(request):
    return Party(request.param)


def test_round_trip_returns_original_payload(party):
    env = party.protect("RT-1", MSG)
    assert party.unprotect(env) == MSG


def test_wire_bytes_exceed_plaintext(party):
    env = party.protect("SZ-1", MSG)
    assert env.wire_bytes() > len(MSG)


@pytest.mark.parametrize("field,stage", [("ciphertext", "aead_tag"), ("nonce", "aead_tag")])
def test_tampered_aead_fields_rejected_at_tag(party, field, stage):
    env = party.protect(f"T-{field}", MSG)
    setattr(env, field, flip(getattr(env, field)))
    with pytest.raises(Rejected) as e:
        party.unprotect(env)
    assert e.value.stage == stage


def test_replay_rejected(party):
    env = party.protect("RP-1", MSG)
    party.unprotect(copy.deepcopy(env))
    with pytest.raises(Rejected) as e:
        party.unprotect(env)
    assert e.value.stage == "replay"


def test_pq_signature_tamper_and_kem_tamper():
    p = Party("pqc")
    env = p.protect("PQ-1", MSG)
    env.pq_sig = flip(env.pq_sig, 9)
    with pytest.raises(Rejected) as e:
        p.unprotect(env)
    assert e.value.stage == "signature_pq"
    env = p.protect("PQ-2", MSG)
    env.kem_ct = flip(env.kem_ct, 3)  # implicit rejection -> wrong key -> tag failure
    with pytest.raises(Rejected) as e:
        p.unprotect(env)
    assert e.value.stage == "aead_tag"


def test_hybrid_needs_both_signatures_valid():
    p = Party("hybrid")
    env = p.protect("H-1", MSG)
    env.ecdsa_sig = flip(env.ecdsa_sig, 12)
    with pytest.raises(Rejected) as e:
        p.unprotect(env)
    assert e.value.stage == "signature_ecdsa"


def test_hybrid_key_depends_on_mlkem_secret():
    p = Party("hybrid")
    env = p.protect("H-2", MSG)
    wrong = copy.copy(p)
    wrong.seen = set()
    wrong.kem_pk, wrong.kem_sk = p.kem.keygen()  # ECDH part still correct
    with pytest.raises(Rejected) as e:
        wrong.unprotect(env)
    assert e.value.stage == "aead_tag"


@pytest.mark.parametrize("alg", ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"])
def test_mlkem_interoperates_across_backends(alg):
    ref, opt = Kem(alg, "reference_python"), Kem(alg, "pqcrypto")
    pk, sk = ref.keygen()
    ss, ct = opt.encaps(pk)
    assert ref.decaps(sk, ct) == ss
    pk, sk = opt.keygen()
    ss, ct = ref.encaps(pk)
    assert opt.decaps(sk, ct) == ss


@pytest.mark.parametrize("alg", ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"])
def test_mldsa_interoperates_across_backends(alg):
    ref, opt = Signer(alg, "reference_python"), Signer(alg, "pqcrypto")
    pk, sk = opt.keygen()
    assert ref.verify(pk, MSG, opt.sign(sk, MSG))
    pk, sk = ref.keygen()
    assert opt.verify(pk, MSG, ref.sign(sk, MSG))


def test_slhdsa_128f_optimized_signature_verifies_in_reference():
    import slhdsa
    opt = Signer("SLH-DSA-SHA2-128f", "pqcrypto")
    pk, sk = opt.keygen()
    sig = opt.sign(sk, MSG)
    assert slhdsa.PublicKey.from_digest(pk, slhdsa.sha2_128f).verify_pure(MSG, sig)


@pytest.mark.parametrize("alg,sizes", [
    ("ML-KEM-768", (1184, 2400, 1088)),
    ("ML-KEM-512", (800, 1632, 768)),
    ("ML-KEM-1024", (1568, 3168, 1568)),
])
def test_mlkem_sizes_match_fips203(alg, sizes):
    k = Kem(alg, "pqcrypto")
    pk, sk = k.keygen()
    ss, ct = k.encaps(pk)
    assert (len(pk), len(sk), len(ct), len(ss)) == sizes + (32,)


@pytest.mark.parametrize("alg,sizes", [("ML-DSA-44", (1312, 2420)), ("ML-DSA-65", (1952, 3309)), ("ML-DSA-87", (2592, 4627))])
def test_mldsa_sizes_match_fips204(alg, sizes):
    s = Signer(alg, "pqcrypto")
    pk, sk = s.keygen()
    assert (len(pk), len(s.sign(sk, MSG))) == sizes
