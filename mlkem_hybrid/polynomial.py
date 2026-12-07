"""Vectorised arithmetic in R_q = Z_q[X]/(X^256 + 1) using NumPy.

Polynomials are int64 arrays whose last axis has length 256. Any leading
axes are treated as a batch, so a module vector of k polynomials is simply an
array of shape (k, 256) and the public matrix A is (k, k, 256). Every
function here works on arbitrary batch shapes, which is what lets K-PKE run
without Python-level loops over polynomials.

The NTT follows FIPS 203 Algorithms 9-12 exactly. ML-KEM uses an
*incomplete* NTT: splitting X^256 + 1 into linear factors would need a
primitive 512th root of unity, and 512 does not divide q - 1 = 3328
(= 13 * 256). With only a 256th root (zeta = 17), X^256 + 1 splits into 128 quadratic factors X^2 - zeta^(2 BitRev7(i) + 1)
rather than 256 linear ones. So after 7 butterfly layers each "coefficient
pair" (f[2i], f[2i+1]) is an element of Z_q[X]/(X^2 - gamma_i), and
multiplication in the NTT domain is 128 small degree-1 products
(BaseCaseMultiply) instead of 256 scalar products.
"""

from __future__ import annotations

import numpy as np

from .params import N, N_INV_128, Q, ZETA


def bitrev7(i: int) -> int:
    """Reverse the 7 low bits of ``i``."""
    return int(f"{i:07b}"[::-1], 2)


#: zetas[i] = 17^BitRev7(i) mod q, consumed in order by the NTT layers.
ZETAS = np.array([pow(ZETA, bitrev7(i), Q) for i in range(128)], dtype=np.int64)
#: gammas[i] = 17^(2 BitRev7(i) + 1) mod q, the modulus of the i-th quadratic factor.
GAMMAS = np.array([pow(ZETA, 2 * bitrev7(i) + 1, Q) for i in range(128)], dtype=np.int64)


def as_poly(values) -> np.ndarray:
    """Return ``values`` as an int64 array reduced into [0, q)."""
    return np.mod(np.asarray(values, dtype=np.int64), Q)


def ntt(f: np.ndarray) -> np.ndarray:
    """Forward NTT (FIPS 203 Algorithm 9), batched over leading axes.

    Layer with half-length ``L`` has ``256 / 2L`` butterfly blocks; block b
    uses twiddle ``ZETAS[i0 + b]`` where ``i0 = 128 / L``. Reshaping the last
    axis to (blocks, 2, L) makes every block's top half ``a`` and bottom half
    ``b`` contiguous, so one layer is three vector operations.
    """
    f = np.array(f, dtype=np.int64, copy=True)
    batch = f.shape[:-1]
    length = 128
    while length >= 2:
        blocks = N // (2 * length)
        zetas = ZETAS[blocks: 2 * blocks]  # i runs from 128/L to 256/L - 1
        view = f.reshape(*batch, blocks, 2, length)
        t = (zetas[:, None] * view[..., 1, :]) % Q
        top = view[..., 0, :]
        view[..., 1, :] = (top - t) % Q
        view[..., 0, :] = (top + t) % Q
        length //= 2
    return f


def intt(f: np.ndarray) -> np.ndarray:
    """Inverse NTT (FIPS 203 Algorithm 10), batched over leading axes."""
    f = np.array(f, dtype=np.int64, copy=True)
    batch = f.shape[:-1]
    length = 2
    while length <= 128:
        blocks = N // (2 * length)
        # Algorithm 10 walks i downward from 127; for this layer it uses
        # zetas[2*blocks - 1], ..., zetas[blocks] in that order.
        zetas = ZETAS[blocks: 2 * blocks][::-1]
        view = f.reshape(*batch, blocks, 2, length)
        top = view[..., 0, :].copy()
        bottom = view[..., 1, :]
        view[..., 0, :] = (top + bottom) % Q
        view[..., 1, :] = (zetas[:, None] * (bottom - top)) % Q
        length *= 2
    return (f * N_INV_128) % Q


def multiply_ntts(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Product of two polynomials in NTT form (FIPS 203 Algorithms 11-12).

    Broadcasts like NumPy multiplication, so ``multiply_ntts(A, s)`` with
    shapes (k, k, 256) and (k, 256) gives the k x k grid of pairwise products.
    """
    f = np.asarray(f, dtype=np.int64)
    g = np.asarray(g, dtype=np.int64)
    a0, a1 = f[..., 0::2], f[..., 1::2]
    b0, b1 = g[..., 0::2], g[..., 1::2]
    c0 = (a0 * b0 + ((a1 * b1) % Q) * GAMMAS) % Q
    c1 = (a0 * b1 + a1 * b0) % Q
    out = np.empty(np.broadcast_shapes(f.shape, g.shape), dtype=np.int64)
    out[..., 0::2] = c0
    out[..., 1::2] = c1
    return out


def matvec_ntt(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Compute ``matrix o vector`` in the NTT domain.

    ``matrix`` has shape (k, k, 256) and ``vector`` (k, 256); entry i of the
    result is sum_j matrix[i, j] * vector[j].
    """
    return multiply_ntts(matrix, vector[None, :, :]).sum(axis=1) % Q


def dot_ntt(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Inner product of two module vectors in NTT form: sum_i u[i] * v[i]."""
    return multiply_ntts(u, v).sum(axis=0) % Q


def poly_mul(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Multiply two ordinary-form polynomials via NTT: NTT^-1(NTT(f) o NTT(g))."""
    return intt(multiply_ntts(ntt(f), ntt(g)))


def schoolbook_mul_numpy(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Negacyclic product via a full linear convolution (O(n^2), NumPy).

    Used as an independent baseline: X^256 = -1, so coefficient 256 + i of the
    linear product wraps around to index i with a minus sign.
    """
    full = np.convolve(np.asarray(f, dtype=np.int64), np.asarray(g, dtype=np.int64))
    out = full[:N].copy()
    out[: N - 1] -= full[N:]
    return out % Q
