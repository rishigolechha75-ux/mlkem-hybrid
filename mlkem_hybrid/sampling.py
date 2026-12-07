"""Hash functions and samplers (FIPS 203 Sections 4.1 and 4.2.2).

ML-KEM instantiates every symmetric primitive from the Keccak family:

* ``H`` = SHA3-256, ``J`` = SHAKE256 with 32-byte output, ``G`` = SHA3-512.
* ``PRF_eta(s, b)`` = SHAKE256(s || b) with 64 * eta bytes of output.
* ``XOF`` = SHAKE128, used by SampleNTT to expand the public matrix A.

SampleNTT is rejection sampling: it reads 3 bytes at a time, splits them into
two 12-bit candidates and keeps those below q. Because the number of bytes it
needs is not fixed, we squeeze a generous block up front and only squeeze
more in the (astronomically rare) case it runs out.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .params import N, Q


def H(data: bytes) -> bytes:
    """SHA3-256."""
    return hashlib.sha3_256(data).digest()


def J(data: bytes) -> bytes:
    """SHAKE256 truncated to 32 bytes (used for the implicit-rejection key)."""
    return hashlib.shake_256(data).digest(32)


def G(data: bytes) -> tuple[bytes, bytes]:
    """SHA3-512 split into two 32-byte halves."""
    digest = hashlib.sha3_512(data).digest()
    return digest[:32], digest[32:]


def prf(eta: int, seed: bytes, nonce: int) -> bytes:
    """PRF_eta(s, b) = SHAKE256(s || b), 64 * eta output bytes."""
    return hashlib.shake_256(seed + bytes([nonce])).digest(64 * eta)


def sample_ntt(seed34: bytes) -> np.ndarray:
    """SampleNTT (Algorithm 7): uniform polynomial in NTT form from a 34-byte seed.

    The seed is rho || j || i. Returns 256 coefficients in [0, q).
    """
    if len(seed34) != 34:
        raise ValueError("SampleNTT expects a 34-byte seed")
    xof = hashlib.shake_128(seed34)
    nbytes = 840  # 280 triples -> 560 candidates; P(fewer than 256 accepted) is negligible
    while True:
        buf = np.frombuffer(xof.digest(nbytes), dtype=np.uint8).astype(np.int64)
        b = buf.reshape(-1, 3)
        d1 = b[:, 0] + 256 * (b[:, 1] & 15)
        d2 = (b[:, 1] >> 4) + 16 * b[:, 2]
        candidates = np.stack([d1, d2], axis=1).reshape(-1)  # spec order: d1 then d2
        accepted = candidates[candidates < Q]
        if accepted.size >= N:
            return accepted[:N].copy()
        nbytes *= 2  # extremely unlikely; re-squeeze a longer prefix of the same stream


def sample_poly_cbd(data: bytes, eta: int) -> np.ndarray:
    """SamplePolyCBD_eta (Algorithm 8): centred binomial noise in [-eta, eta], stored mod q.

    Each coefficient is (sum of eta bits) - (sum of the next eta bits).
    """
    if len(data) != 64 * eta:
        raise ValueError(f"SamplePolyCBD_{eta} expects {64 * eta} bytes")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little").astype(np.int64)
    bits = bits.reshape(N, 2, eta).sum(axis=2)
    return (bits[:, 0] - bits[:, 1]) % Q


def expand_matrix(rho: bytes, k: int) -> np.ndarray:
    """Generate the public matrix A_hat (k x k x 256) from rho, A[i, j] = SampleNTT(rho || j || i)."""
    A = np.empty((k, k, N), dtype=np.int64)
    for i in range(k):
        for j in range(k):
            A[i, j] = sample_ntt(rho + bytes([j, i]))
    return A


def sample_noise_vector(seed: bytes, eta: int, k: int, start_nonce: int) -> np.ndarray:
    """k CBD polynomials using nonces start_nonce .. start_nonce + k - 1."""
    return np.stack([sample_poly_cbd(prf(eta, seed, start_nonce + i), eta) for i in range(k)])
