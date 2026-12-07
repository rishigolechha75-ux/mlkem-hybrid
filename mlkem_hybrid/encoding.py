"""Byte encoding and compression (FIPS 203 Section 4.2.1).

ByteEncode_d packs 256 d-bit integers into 32*d bytes, least-significant bit
first. Compress_d maps Z_q to d-bit integers by rounding (2^d / q) * x, which
is how ML-KEM shrinks ciphertexts: the rounding error behaves like extra
noise, and the parameters are chosen so total noise stays below q/4.
"""

from __future__ import annotations

import numpy as np

from .params import N, Q


def byte_encode(f: np.ndarray, d: int) -> bytes:
    """ByteEncode_d (Algorithm 5). Works on (..., 256) arrays, concatenating polynomials."""
    f = np.asarray(f, dtype=np.int64)
    if f.shape[-1] != N:
        raise ValueError("last axis must have length 256")
    limit = Q if d == 12 else (1 << d)
    if f.size and (f.min() < 0 or f.max() >= limit):
        raise ValueError(f"coefficients out of range for d={d}")
    bits = (f[..., None] >> np.arange(d, dtype=np.int64)) & 1
    return np.packbits(bits.astype(np.uint8).reshape(-1), bitorder="little").tobytes()


def byte_decode(data: bytes, d: int, count: int = 1) -> np.ndarray:
    """ByteDecode_d (Algorithm 6). Returns shape (count, 256), or (256,) when count == 1.

    For d = 12 the result is reduced mod q, as the specification requires;
    callers that need to *reject* non-canonical encodings (the encapsulation
    key check) compare re-encoding against the input instead.
    """
    expected = 32 * d * count
    if len(data) != expected:
        raise ValueError(f"expected {expected} bytes for d={d}, count={count}, got {len(data)}")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    values = bits.reshape(count, N, d).astype(np.int64) @ (1 << np.arange(d, dtype=np.int64))
    if d == 12:
        values %= Q
    return values[0] if count == 1 else values


def compress(x: np.ndarray, d: int) -> np.ndarray:
    """Compress_d(x) = round((2^d / q) x) mod 2^d, in exact integer arithmetic."""
    x = np.asarray(x, dtype=np.int64)
    return (((x << d) + Q // 2) // Q) & ((1 << d) - 1)


def decompress(y: np.ndarray, d: int) -> np.ndarray:
    """Decompress_d(y) = round((q / 2^d) y)."""
    y = np.asarray(y, dtype=np.int64)
    return (y * Q + (1 << (d - 1))) >> d
