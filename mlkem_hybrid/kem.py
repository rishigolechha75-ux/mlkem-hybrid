"""ML-KEM key encapsulation (FIPS 203 Sections 6 and 7).

The ``*_internal`` functions are the deterministic algorithms that the NIST
ACVP known-answer tests exercise: all randomness is passed in. The public
``keygen`` / ``encaps`` / ``decaps`` draw that randomness from
``os.urandom`` and run the input checks of Section 7.

ML-KEM turns K-PKE into a CCA-secure KEM with the Fujisaki-Okamoto transform:
the encapsulator derives its encryption randomness from the message itself,
so the decapsulator can *re-encrypt* the recovered message and check that it
gets exactly the ciphertext it received. If not, it returns a pseudorandom
"implicit rejection" key J(z || c) instead of an error, so an attacker who
submits malformed ciphertexts learns nothing from the response.

Not constant time: this is NumPy on a general-purpose interpreter. The
re-encryption comparison uses ``hmac.compare_digest`` and the rejection
branch is a select rather than an early return, but timing still leaks
through NumPy and Python internals. Educational use only.
"""

from __future__ import annotations

import hmac
import os
from dataclasses import dataclass

from . import kpke
from .encoding import byte_decode, byte_encode
from .params import ML_KEM_768, ParameterSet
from .sampling import G, H, J


@dataclass(frozen=True)
class KeyPair:
    """An ML-KEM key pair: encapsulation key ek (public) and decapsulation key dk (private)."""

    ek: bytes
    dk: bytes


def keygen_internal(d: bytes, z: bytes, params: ParameterSet = ML_KEM_768) -> KeyPair:
    """ML-KEM.KeyGen_internal (Algorithm 16).

    dk = dk_pke || ek || H(ek) || z, so decapsulation has everything it needs
    to re-encrypt and to compute the rejection key.
    """
    if len(z) != 32:
        raise ValueError("z must be 32 bytes")
    ek_pke, dk_pke = kpke.keygen(d, params)
    dk = dk_pke + ek_pke + H(ek_pke) + z
    return KeyPair(ek=ek_pke, dk=dk)


def encaps_internal(ek: bytes, m: bytes, params: ParameterSet = ML_KEM_768) -> tuple[bytes, bytes]:
    """ML-KEM.Encaps_internal (Algorithm 17). Returns (shared_key, ciphertext)."""
    if len(m) != 32:
        raise ValueError("m must be 32 bytes")
    K, r = G(m + H(ek))
    c = kpke.encrypt(ek, m, r, params)
    return K, c


def decaps_internal(dk: bytes, c: bytes, params: ParameterSet = ML_KEM_768) -> bytes:
    """ML-KEM.Decaps_internal (Algorithm 18), with implicit rejection."""
    k = params.k
    dk_pke = dk[: 384 * k]
    ek_pke = dk[384 * k: 768 * k + 32]
    h = dk[768 * k + 32: 768 * k + 64]
    z = dk[768 * k + 64: 768 * k + 96]
    m_prime = kpke.decrypt(dk_pke, c, params)
    K_prime, r_prime = G(m_prime + h)
    K_bar = J(z + c)
    c_prime = kpke.encrypt(ek_pke, m_prime, r_prime, params)
    ok = hmac.compare_digest(c, c_prime)
    # Select without branching on secret data at the Python level (best effort only).
    mask = 0xFF if ok else 0x00
    return bytes((a & mask) | (b & ~mask & 0xFF) for a, b in zip(K_prime, K_bar))


# ---------------------------------------------------------------------------
# Input validation (FIPS 203 Section 7.2 and 7.3)
# ---------------------------------------------------------------------------

def check_encapsulation_key(ek: bytes, params: ParameterSet) -> bool:
    """Type check + modulus check: every 12-bit coefficient of t must already be < q."""
    if len(ek) != params.ek_size:
        return False
    k = params.k
    t_bytes = ek[: 384 * k]
    return byte_encode(byte_decode(t_bytes, 12, count=k).reshape(k, 256), 12) == t_bytes


def check_decapsulation_key(dk: bytes, params: ParameterSet) -> bool:
    """Type check + hash check: the embedded H(ek) must match the embedded ek."""
    if len(dk) != params.dk_size:
        return False
    k = params.k
    return H(dk[384 * k: 768 * k + 32]) == dk[768 * k + 32: 768 * k + 64]


# ---------------------------------------------------------------------------
# Randomised public API (Algorithms 19-21)
# ---------------------------------------------------------------------------

def keygen(params: ParameterSet = ML_KEM_768) -> KeyPair:
    """ML-KEM.KeyGen: fresh key pair from the OS CSPRNG."""
    return keygen_internal(os.urandom(32), os.urandom(32), params)


def encaps(ek: bytes, params: ParameterSet = ML_KEM_768) -> tuple[bytes, bytes]:
    """ML-KEM.Encaps: returns (shared_key, ciphertext). Raises ValueError on a malformed ek."""
    if not check_encapsulation_key(ek, params):
        raise ValueError("invalid encapsulation key")
    return encaps_internal(ek, os.urandom(32), params)


def decaps(dk: bytes, c: bytes, params: ParameterSet = ML_KEM_768) -> bytes:
    """ML-KEM.Decaps: returns the shared key (or the implicit-rejection key for a bad ciphertext)."""
    if len(c) != params.ct_size:
        raise ValueError("invalid ciphertext length")
    if not check_decapsulation_key(dk, params):
        raise ValueError("invalid decapsulation key")
    return decaps_internal(dk, c, params)
