"""ML-KEM correctness, input checks, implicit rejection and interoperability."""

import os

import numpy as np
import pytest

from mlkem_hybrid import kem, kpke
from mlkem_hybrid.params import ML_KEM_512, ML_KEM_768, ML_KEM_1024, PARAMETER_SETS, get_params
from mlkem_hybrid.sampling import sample_ntt, sample_poly_cbd

ALL = [ML_KEM_512, ML_KEM_768, ML_KEM_1024]


@pytest.mark.parametrize("params", ALL, ids=lambda p: p.name)
def test_roundtrip_and_sizes(params):
    kp = kem.keygen(params)
    assert len(kp.ek) == params.ek_size
    assert len(kp.dk) == params.dk_size
    K, c = kem.encaps(kp.ek, params)
    assert len(c) == params.ct_size and len(K) == 32
    assert kem.decaps(kp.dk, c, params) == K


def test_known_sizes_from_fips203_table3():
    assert [(p.ek_size, p.dk_size, p.ct_size) for p in ALL] == [
        (800, 1632, 768), (1184, 2400, 1088), (1568, 3168, 1568)]


def test_get_params_aliases():
    assert get_params("768") is ML_KEM_768
    assert get_params("ML-KEM-1024") is ML_KEM_1024
    with pytest.raises(ValueError):
        get_params("999")
    assert set(PARAMETER_SETS) == {"ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"}


def test_internal_functions_are_deterministic():
    d, z, m = b"\x01" * 32, b"\x02" * 32, b"\x03" * 32
    a = kem.keygen_internal(d, z)
    b = kem.keygen_internal(d, z)
    assert a == b
    assert kem.encaps_internal(a.ek, m) == kem.encaps_internal(b.ek, m)


@pytest.mark.parametrize("params", ALL, ids=lambda p: p.name)
def test_implicit_rejection(params):
    kp = kem.keygen(params)
    K, c = kem.encaps(kp.ek, params)
    tampered = bytearray(c)
    tampered[5] ^= 0x01
    K_bad = kem.decaps(kp.dk, bytes(tampered), params)
    assert K_bad != K
    # Rejection key is J(z || c): deterministic for the same bad ciphertext.
    assert K_bad == kem.decaps(kp.dk, bytes(tampered), params)
    from mlkem_hybrid.sampling import J
    assert K_bad == J(kp.dk[-32:] + bytes(tampered))


def test_encaps_rejects_noncanonical_key():
    kp = kem.keygen()
    ek = bytearray(kp.ek)
    ek[0], ek[1] = 0xFF, 0x0F  # coefficient 4095 >= q
    with pytest.raises(ValueError):
        kem.encaps(bytes(ek))
    with pytest.raises(ValueError):
        kem.encaps(kp.ek[:-1])


def test_decaps_rejects_bad_key_and_ciphertext_length():
    kp = kem.keygen()
    K, c = kem.encaps(kp.ek)
    with pytest.raises(ValueError):
        kem.decaps(kp.dk, c[:-1])
    dk = bytearray(kp.dk)
    dk[1200] ^= 1  # inside the embedded ek, so H(ek) no longer matches
    with pytest.raises(ValueError):
        kem.decaps(bytes(dk), c)


def test_internal_input_lengths():
    with pytest.raises(ValueError):
        kem.keygen_internal(b"x" * 31, b"z" * 32)
    with pytest.raises(ValueError):
        kem.keygen_internal(b"x" * 32, b"z" * 31)
    with pytest.raises(ValueError):
        kem.encaps_internal(kem.keygen().ek, b"m" * 31)


def test_kpke_noise_stays_below_q_over_4():
    kp = kem.keygen()
    dk_pke = kp.dk[: 384 * 3]
    for _ in range(5):
        m = os.urandom(32)
        c = kpke.encrypt(kp.ek, m, os.urandom(32), ML_KEM_768)
        assert kpke.decrypt(dk_pke, c, ML_KEM_768) == m
        assert kpke._noise_budget(dk_pke, c, m, ML_KEM_768) < 3329 // 4


def test_samplers():
    a = sample_ntt(b"\x00" * 34)
    assert a.shape == (256,) and a.min() >= 0 and a.max() < 3329
    with pytest.raises(ValueError):
        sample_ntt(b"\x00" * 33)
    for eta in (2, 3):
        e = sample_poly_cbd(os.urandom(64 * eta), eta)
        centred = np.where(e > 3329 // 2, e - 3329, e)
        assert np.abs(centred).max() <= eta
    with pytest.raises(ValueError):
        sample_poly_cbd(b"\x00" * 10, 2)


# --- Interoperability with independent implementations ----------------------

def test_interop_with_pure_python_kyber_py():
    ml_kem = pytest.importorskip("kyber_py.ml_kem")
    impls = {512: ml_kem.ML_KEM_512, 768: ml_kem.ML_KEM_768, 1024: ml_kem.ML_KEM_1024}
    for params in ALL:
        other = impls[params.k * 256]
        d, z, m = os.urandom(32), os.urandom(32), os.urandom(32)
        ek, dk = other._keygen_internal(d, z)
        ours = kem.keygen_internal(d, z, params)
        assert (ours.ek, ours.dk) == (ek, dk)
        assert kem.encaps_internal(ek, m, params) == other._encaps_internal(ek, m)


def test_interop_with_cryptography_native():
    mlkem = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mlkem")
    for params, cls in [(ML_KEM_768, mlkem.MLKEM768PrivateKey), (ML_KEM_1024, mlkem.MLKEM1024PrivateKey)]:
        d, z = os.urandom(32), os.urandom(32)
        ours = kem.keygen_internal(d, z, params)
        theirs = cls.from_seed_bytes(d + z)
        assert theirs.public_key().public_bytes_raw() == ours.ek
        K, c = theirs.public_key().encapsulate()
        assert kem.decaps(ours.dk, c, params) == K
        K2, c2 = kem.encaps(ours.ek, params)
        assert theirs.decapsulate(c2) == K2
