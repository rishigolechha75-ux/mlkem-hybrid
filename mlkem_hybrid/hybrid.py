"""Hybrid X25519 + ML-KEM-768 key encapsulation, following the X-Wing construction.

Why hybrid: ML-KEM is new, and lattice schemes have a shorter cryptanalysis
history than elliptic curves. X25519 is well studied but falls to a large
quantum computer. Combining both means an attacker has to break *both* to
learn the session key, which is why TLS (X25519MLKEM768), Signal (PQXDH) and
SSH (mlkem768x25519) all shipped hybrids first.

The combiner matters. Naively hashing ss_M || ss_X is not enough in general;
X-Wing (draft-connolly-cfrg-xwing-kem) shows that for ML-KEM specifically it
is sufficient to hash

    SHA3-256(ss_M || ss_X || ct_X || pk_X || label)

because ML-KEM's own shared key already binds its ciphertext and public key
(it is derived from G(m || H(ek)) and checked by re-encryption), so only the
X25519 transcript has to be bound explicitly. The label is the six bytes
``\\./`` ``/^\\`` (hex 5c2e2f2f5e5c).

Key generation is derived from a single 32-byte seed expanded with SHAKE256
into the ML-KEM (d, z) seeds and the X25519 secret, so the private key is
just 32 bytes. This module is checked against the draft's published test
vectors in ``scripts/evaluate.py``.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from . import kem
from .params import ML_KEM_768

LABEL = bytes.fromhex("5c2e2f2f5e5c")
PK_SIZE = ML_KEM_768.ek_size + 32  # 1216
CT_SIZE = ML_KEM_768.ct_size + 32  # 1120
SK_SIZE = 32


def _x25519_public(sk: bytes) -> bytes:
    return X25519PrivateKey.from_private_bytes(sk).public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def _x25519(sk: bytes, pk: bytes) -> bytes:
    return X25519PrivateKey.from_private_bytes(sk).exchange(X25519PublicKey.from_public_bytes(pk))


@dataclass(frozen=True)
class ExpandedKey:
    """The pieces derived from a 32-byte hybrid secret key."""

    dk_m: bytes
    sk_x: bytes
    pk_m: bytes
    pk_x: bytes


def expand_secret_key(seed: bytes) -> ExpandedKey:
    """SHAKE256(seed) -> 96 bytes: ML-KEM d || z, then the X25519 scalar."""
    if len(seed) != SK_SIZE:
        raise ValueError("hybrid secret key must be 32 bytes")
    expanded = hashlib.shake_256(seed).digest(96)
    kp = kem.keygen_internal(expanded[:32], expanded[32:64], ML_KEM_768)
    sk_x = expanded[64:96]
    return ExpandedKey(dk_m=kp.dk, sk_x=sk_x, pk_m=kp.ek, pk_x=_x25519_public(sk_x))


def combiner(ss_m: bytes, ss_x: bytes, ct_x: bytes, pk_x: bytes) -> bytes:
    """SHA3-256(ss_M || ss_X || ct_X || pk_X || label)."""
    return hashlib.sha3_256(ss_m + ss_x + ct_x + pk_x + LABEL).digest()


def generate_keypair_derand(seed: bytes) -> tuple[bytes, bytes]:
    """Deterministic key generation. Returns (sk, pk) with sk = seed, pk = pk_M || pk_X."""
    ex = expand_secret_key(seed)
    return seed, ex.pk_m + ex.pk_x


def generate_keypair() -> tuple[bytes, bytes]:
    """Random key generation from the OS CSPRNG."""
    return generate_keypair_derand(os.urandom(32))


def encapsulate_derand(pk: bytes, eseed: bytes) -> tuple[bytes, bytes]:
    """Deterministic encapsulation. eseed = ML-KEM message m (32) || ephemeral X25519 scalar (32).

    Returns (shared_secret, ciphertext) with ciphertext = ct_M || ct_X.
    """
    if len(pk) != PK_SIZE:
        raise ValueError(f"hybrid public key must be {PK_SIZE} bytes")
    if len(eseed) != 64:
        raise ValueError("eseed must be 64 bytes")
    pk_m, pk_x = pk[: ML_KEM_768.ek_size], pk[ML_KEM_768.ek_size:]
    if not kem.check_encapsulation_key(pk_m, ML_KEM_768):
        raise ValueError("invalid ML-KEM encapsulation key")
    ek_x = eseed[32:]
    ct_x = _x25519_public(ek_x)
    ss_x = _x25519(ek_x, pk_x)
    ss_m, ct_m = kem.encaps_internal(pk_m, eseed[:32], ML_KEM_768)
    return combiner(ss_m, ss_x, ct_x, pk_x), ct_m + ct_x


def encapsulate(pk: bytes) -> tuple[bytes, bytes]:
    """Randomised encapsulation."""
    return encapsulate_derand(pk, os.urandom(64))


def decapsulate(ct: bytes, sk: bytes) -> bytes:
    """Recover the shared secret. A tampered ML-KEM part yields an unrelated key (implicit rejection)."""
    if len(ct) != CT_SIZE:
        raise ValueError(f"hybrid ciphertext must be {CT_SIZE} bytes")
    ex = expand_secret_key(sk)
    ct_m, ct_x = ct[: ML_KEM_768.ct_size], ct[ML_KEM_768.ct_size:]
    ss_m = kem.decaps_internal(ex.dk_m, ct_m, ML_KEM_768)
    ss_x = _x25519(ex.sk_x, ct_x)
    return combiner(ss_m, ss_x, ct_x, ex.pk_x)


# ---------------------------------------------------------------------------
# A tiny authenticated channel on top of the hybrid KEM (demo / CLI)
# ---------------------------------------------------------------------------

def derive_channel_keys(shared_secret: bytes, transcript: bytes) -> tuple[bytes, bytes]:
    """HKDF-SHA256 the KEM output into two directional AES-256-GCM keys, bound to the transcript."""
    okm = HKDF(algorithm=hashes.SHA256(), length=64, salt=hashlib.sha256(transcript).digest(),
               info=b"mlkem-hybrid channel v1").derive(shared_secret)
    return okm[:32], okm[32:]


def seal(key: bytes, plaintext: bytes, aad: bytes = b"") -> bytes:
    """AES-256-GCM with a random 96-bit nonce prepended to the output."""
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, aad)


def open_sealed(key: bytes, sealed: bytes, aad: bytes = b"") -> bytes:
    """Inverse of :func:`seal`; raises ``cryptography.exceptions.InvalidTag`` on tampering."""
    return AESGCM(key).decrypt(sealed[:12], sealed[12:], aad)
