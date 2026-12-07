"""Scalar pure-Python reference arithmetic, written line-by-line from FIPS 203.

This module exists for two reasons:

1. It is an independent, loop-for-loop transcription of the specification's
   pseudocode, so tests can cross-check the vectorised NumPy code against it.
2. It is the "naive" baseline in the benchmarks (scalar NTT and O(n^2)
   schoolbook multiplication in plain Python).
"""

from __future__ import annotations

from .params import N, N_INV_128, Q, ZETA


def _bitrev7(i: int) -> int:
    return int(f"{i:07b}"[::-1], 2)


ZETAS = [pow(ZETA, _bitrev7(i), Q) for i in range(128)]
GAMMAS = [pow(ZETA, 2 * _bitrev7(i) + 1, Q) for i in range(128)]


def ntt_ref(f: list[int]) -> list[int]:
    """FIPS 203 Algorithm 9, verbatim."""
    f = list(f)
    i = 1
    length = 128
    while length >= 2:
        for start in range(0, N, 2 * length):
            zeta = ZETAS[i]
            i += 1
            for j in range(start, start + length):
                t = (zeta * f[j + length]) % Q
                f[j + length] = (f[j] - t) % Q
                f[j] = (f[j] + t) % Q
        length //= 2
    return f


def intt_ref(f: list[int]) -> list[int]:
    """FIPS 203 Algorithm 10, verbatim."""
    f = list(f)
    i = 127
    length = 2
    while length <= 128:
        for start in range(0, N, 2 * length):
            zeta = ZETAS[i]
            i -= 1
            for j in range(start, start + length):
                t = f[j]
                f[j] = (t + f[j + length]) % Q
                f[j + length] = (zeta * (f[j + length] - t)) % Q
        length *= 2
    return [(x * N_INV_128) % Q for x in f]


def multiply_ntts_ref(f: list[int], g: list[int]) -> list[int]:
    """FIPS 203 Algorithms 11 and 12, verbatim."""
    h = [0] * N
    for i in range(128):
        a0, a1, b0, b1 = f[2 * i], f[2 * i + 1], g[2 * i], g[2 * i + 1]
        h[2 * i] = (a0 * b0 + a1 * b1 * GAMMAS[i]) % Q
        h[2 * i + 1] = (a0 * b1 + a1 * b0) % Q
    return h


def poly_mul_ntt_ref(f: list[int], g: list[int]) -> list[int]:
    """Negacyclic product through the scalar NTT."""
    return intt_ref(multiply_ntts_ref(ntt_ref(f), ntt_ref(g)))


def schoolbook_mul_ref(f: list[int], g: list[int]) -> list[int]:
    """O(n^2) negacyclic product in R_q using the rule X^256 = -1."""
    out = [0] * N
    for i in range(N):
        fi = f[i]
        if fi == 0:
            continue
        for j in range(N):
            k = i + j
            if k < N:
                out[k] += fi * g[j]
            else:
                out[k - N] -= fi * g[j]
    return [x % Q for x in out]
