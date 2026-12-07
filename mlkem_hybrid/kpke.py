"""K-PKE: the IND-CPA public-key encryption scheme underneath ML-KEM (FIPS 203 Section 5).

K-PKE is Module-LWE encryption:

* KeyGen picks a public matrix A (from a seed rho), small secret s and small
  error e, and publishes t = A s + e. Recovering s from (A, t) is the
  Module-LWE problem.
* Encrypt picks fresh small y, e1, e2 and sends
  u = A^T y + e1 and v = t^T y + e2 + Decompress_1(m), i.e. the message bits
  are placed at 0 or ~q/2.
* Decrypt computes v - s^T u = m * q/2 + (small noise) and rounds each
  coefficient to the nearer of 0 and q/2.

K-PKE on its own is only secure against passive attackers; ML-KEM wraps it
with the Fujisaki-Okamoto transform (see ``kem.py``).
"""

from __future__ import annotations

import numpy as np

from .encoding import byte_decode, byte_encode, compress, decompress
from .params import ParameterSet
from .polynomial import dot_ntt, intt, matvec_ntt, ntt
from .sampling import G, expand_matrix, prf, sample_noise_vector, sample_poly_cbd


def keygen(d: bytes, params: ParameterSet) -> tuple[bytes, bytes]:
    """K-PKE.KeyGen (Algorithm 13). Returns (ek_pke, dk_pke)."""
    if len(d) != 32:
        raise ValueError("d must be 32 bytes")
    k = params.k
    rho, sigma = G(d + bytes([k]))  # domain-separated by k (FIPS 203 final)
    A = expand_matrix(rho, k)
    s = ntt(sample_noise_vector(sigma, params.eta1, k, 0))
    e = ntt(sample_noise_vector(sigma, params.eta1, k, k))
    t = (matvec_ntt(A, s) + e) % 3329
    ek = byte_encode(t, 12) + rho
    dk = byte_encode(s, 12)
    return ek, dk


def encrypt(ek: bytes, m: bytes, r: bytes, params: ParameterSet) -> bytes:
    """K-PKE.Encrypt (Algorithm 14): encrypt a 32-byte message with randomness r."""
    k = params.k
    t = byte_decode(ek[: 384 * k], 12, count=k).reshape(k, 256)
    rho = ek[384 * k:]
    A = expand_matrix(rho, k)
    y = ntt(sample_noise_vector(r, params.eta1, k, 0))
    e1 = sample_noise_vector(r, params.eta2, k, k)
    e2 = sample_poly_cbd(prf(params.eta2, r, 2 * k), params.eta2)
    # A^T y: swap the matrix axes rather than building a transposed copy of the seed expansion.
    u = (intt(matvec_ntt(A.transpose(1, 0, 2), y)) + e1) % 3329
    mu = decompress(byte_decode(m, 1), 1)
    v = (intt(dot_ntt(t, y)) + e2 + mu) % 3329
    c1 = byte_encode(compress(u, params.du), params.du)
    c2 = byte_encode(compress(v, params.dv), params.dv)
    return c1 + c2


def decrypt(dk: bytes, c: bytes, params: ParameterSet) -> bytes:
    """K-PKE.Decrypt (Algorithm 15): recover the 32-byte message."""
    k, du, dv = params.k, params.du, params.dv
    split = 32 * du * k
    u = decompress(byte_decode(c[:split], du, count=k).reshape(k, 256), du)
    v = decompress(byte_decode(c[split:], dv), dv)
    s = byte_decode(dk, 12, count=k).reshape(k, 256)
    w = (v - intt(dot_ntt(s, ntt(u)))) % 3329
    return byte_encode(compress(w, 1), 1)


def _noise_budget(dk: bytes, c: bytes, m: bytes, params: ParameterSet) -> int:
    """Largest |w_i - m_i * q/2| (centred) seen during decryption. Used by the evaluation."""
    k, du, dv = params.k, params.du, params.dv
    split = 32 * du * k
    u = decompress(byte_decode(c[:split], du, count=k).reshape(k, 256), du)
    v = decompress(byte_decode(c[split:], dv), dv)
    s = byte_decode(dk, 12, count=k).reshape(k, 256)
    w = (v - intt(dot_ntt(s, ntt(u)))) % 3329
    target = decompress(byte_decode(m, 1), 1)
    diff = (w - target) % 3329
    diff = np.where(diff > 3329 // 2, diff - 3329, diff)
    return int(np.abs(diff).max())
