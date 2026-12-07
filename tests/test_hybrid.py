"""Hybrid X25519 + ML-KEM-768 (X-Wing construction) and the demo channel."""

import os

import pytest
from cryptography.exceptions import InvalidTag

from mlkem_hybrid import hybrid
from mlkem_hybrid.params import ML_KEM_768


def test_roundtrip_and_sizes():
    sk, pk = hybrid.generate_keypair()
    assert len(sk) == 32 and len(pk) == hybrid.PK_SIZE == 1216
    ss, ct = hybrid.encapsulate(pk)
    assert len(ct) == hybrid.CT_SIZE == 1120 and len(ss) == 32
    assert hybrid.decapsulate(ct, sk) == ss


def test_label_bytes():
    assert hybrid.LABEL == b"\\./" + b"/^\\"


def test_derand_is_deterministic():
    seed, eseed = b"\x07" * 32, b"\x09" * 64
    sk, pk = hybrid.generate_keypair_derand(seed)
    assert hybrid.encapsulate_derand(pk, eseed) == hybrid.encapsulate_derand(pk, eseed)


def test_tampering_either_half_changes_key():
    sk, pk = hybrid.generate_keypair()
    ss, ct = hybrid.encapsulate(pk)
    for pos in (10, ML_KEM_768.ct_size + 3):  # inside ct_M, inside ct_X
        bad = bytearray(ct)
        bad[pos] ^= 0x40
        assert hybrid.decapsulate(bytes(bad), sk) != ss


def test_wrong_secret_key_gives_different_secret():
    sk, pk = hybrid.generate_keypair()
    ss, ct = hybrid.encapsulate(pk)
    other_sk, _ = hybrid.generate_keypair()
    assert hybrid.decapsulate(ct, other_sk) != ss


def test_combiner_depends_on_every_input():
    parts = [os.urandom(32) for _ in range(4)]
    base = hybrid.combiner(*parts)
    for i in range(4):
        changed = list(parts)
        changed[i] = bytes(32)
        assert hybrid.combiner(*changed) != base


def test_one_broken_component_does_not_reveal_key():
    """An attacker who learns ss_X (X25519 broken) but not ss_M still cannot compute the key."""
    sk, pk = hybrid.generate_keypair()
    eseed = os.urandom(64)
    ss, ct = hybrid.encapsulate_derand(pk, eseed)
    ex = hybrid.expand_secret_key(sk)
    ct_x = ct[ML_KEM_768.ct_size:]
    ss_x = hybrid._x25519(eseed[32:], ex.pk_x)  # what a quantum attacker could recover
    guess = hybrid.combiner(os.urandom(32), ss_x, ct_x, ex.pk_x)
    assert guess != ss


def test_input_validation():
    sk, pk = hybrid.generate_keypair()
    with pytest.raises(ValueError):
        hybrid.encapsulate(pk[:-1])
    with pytest.raises(ValueError):
        hybrid.encapsulate_derand(pk, b"\x00" * 63)
    with pytest.raises(ValueError):
        hybrid.decapsulate(b"\x00" * 10, sk)
    with pytest.raises(ValueError):
        hybrid.expand_secret_key(b"\x00" * 31)
    bad_pk = bytearray(pk)
    bad_pk[0], bad_pk[1] = 0xFF, 0x0F
    with pytest.raises(ValueError):
        hybrid.encapsulate(bytes(bad_pk))


def test_channel_roundtrip_and_tamper_detection():
    sk, pk = hybrid.generate_keypair()
    ss, ct = hybrid.encapsulate(pk)
    k_send, _ = hybrid.derive_channel_keys(ss, pk + ct)
    k_recv, _ = hybrid.derive_channel_keys(hybrid.decapsulate(ct, sk), pk + ct)
    sealed = hybrid.seal(k_send, b"hello", aad=b"hdr")
    assert hybrid.open_sealed(k_recv, sealed, aad=b"hdr") == b"hello"
    bad = bytearray(sealed)
    bad[-1] ^= 1
    with pytest.raises(InvalidTag):
        hybrid.open_sealed(k_recv, bytes(bad), aad=b"hdr")
    # Different transcript -> different keys.
    assert hybrid.derive_channel_keys(ss, b"other")[0] != k_send
