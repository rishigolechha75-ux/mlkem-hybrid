"""NTT, polynomial multiplication and encoding against the scalar reference."""

import numpy as np
import pytest

from mlkem_hybrid import reference as ref
from mlkem_hybrid.encoding import byte_decode, byte_encode, compress, decompress
from mlkem_hybrid.params import Q
from mlkem_hybrid.polynomial import intt, multiply_ntts, ntt, poly_mul, schoolbook_mul_numpy

rng = np.random.default_rng(1234)


def rand_poly(*shape):
    return rng.integers(0, Q, size=(*shape, 256), dtype=np.int64)


def test_ntt_matches_reference():
    f = rand_poly()
    assert ntt(f).tolist() == ref.ntt_ref(f.tolist())


def test_intt_matches_reference():
    f = rand_poly()
    assert intt(f).tolist() == ref.intt_ref(f.tolist())


def test_ntt_roundtrip_batched():
    f = rand_poly(3, 4)
    assert np.array_equal(intt(ntt(f)), f)


def test_ntt_of_zero_and_one():
    assert not ntt(np.zeros(256, dtype=np.int64)).any()
    one = np.zeros(256, dtype=np.int64)
    one[0] = 1
    # The constant 1 maps to (1, 0) in every quadratic factor.
    expected = np.tile([1, 0], 128)
    assert np.array_equal(ntt(one), expected)


def test_base_multiply_matches_reference():
    f, g = rand_poly(), rand_poly()
    assert multiply_ntts(f, g).tolist() == ref.multiply_ntts_ref(f.tolist(), g.tolist())


def test_ntt_multiplication_equals_schoolbook():
    f, g = rand_poly(), rand_poly()
    expected = ref.schoolbook_mul_ref(f.tolist(), g.tolist())
    assert poly_mul(f, g).tolist() == expected
    assert schoolbook_mul_numpy(f, g).tolist() == expected


def test_negacyclic_wraparound():
    # X^255 * X = X^256 = -1
    f = np.zeros(256, dtype=np.int64)
    g = np.zeros(256, dtype=np.int64)
    f[255] = 1
    g[1] = 1
    out = poly_mul(f, g)
    assert out[0] == Q - 1 and out[1:].sum() == 0


@pytest.mark.parametrize("d", [1, 4, 5, 10, 11, 12])
def test_byte_encode_roundtrip(d):
    limit = Q if d == 12 else 1 << d
    f = rng.integers(0, limit, size=(3, 256), dtype=np.int64)
    data = byte_encode(f, d)
    assert len(data) == 3 * 32 * d
    assert np.array_equal(byte_decode(data, d, count=3), f)


def test_byte_encode_rejects_out_of_range():
    with pytest.raises(ValueError):
        byte_encode(np.full(256, 16), 4)
    with pytest.raises(ValueError):
        byte_encode(np.zeros(255, dtype=np.int64), 4)


def test_byte_decode_rejects_wrong_length():
    with pytest.raises(ValueError):
        byte_decode(b"\x00" * 10, 12)


def test_byte_decode_d12_reduces_mod_q():
    data = byte_encode(np.zeros(256, dtype=np.int64), 12)
    raw = bytearray(data)
    raw[0], raw[1] = 0xFF, 0x0F  # first coefficient = 4095 > q
    assert byte_decode(bytes(raw), 12)[0] == 4095 % Q


@pytest.mark.parametrize("d", [1, 4, 5, 10, 11])
def test_compression_error_bound(d):
    x = np.arange(Q, dtype=np.int64)
    y = decompress(compress(x, d), d)
    err = np.abs(((y - x) + Q // 2) % Q - Q // 2)
    # FIPS 203 eq. (4.9): |Decompress(Compress(x)) - x| mod+- q <= round(q / 2^(d+1))
    assert err.max() <= round(Q / (1 << (d + 1)))
    assert compress(x, d).max() < (1 << d)
