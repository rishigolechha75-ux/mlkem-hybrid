"""Official known-answer tests (NIST ACVP for FIPS 203, X-Wing draft vectors).

Vectors are downloaded on first use and cached in data/. Without network
access and without a cache these tests are skipped, not failed.
"""

import urllib.error

import pytest

from mlkem_hybrid import vectors


def _load(fn):
    try:
        return fn()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:  # offline
        pytest.skip(f"test vectors unavailable: {exc}")


def test_acvp_all_groups_pass():
    res = _load(vectors.run_acvp)
    assert res.total == 240
    assert res.failures == []
    functions = {key.split(" ", 1)[1] for key in res.passed}
    assert functions == {"keyGen", "encapsulation", "decapsulation",
                         "encapsulationKeyCheck", "decapsulationKeyCheck"}


def test_xwing_vectors_pass():
    res = _load(vectors.run_xwing)
    assert res.total == 3 and res.failures == []


def test_kat_detects_a_wrong_parameter(monkeypatch):
    """Sanity check that the KAT harness has teeth: a subtly wrong eta1 must fail."""
    import dataclasses

    from mlkem_hybrid import params

    broken = dataclasses.replace(params.ML_KEM_512, eta1=2)
    monkeypatch.setitem(params.PARAMETER_SETS, "ML-KEM-512", broken)
    res = _load(lambda: vectors.run_acvp(limit_per_group=2))
    assert any(k.startswith("ML-KEM-512") for k in res.failed)
    assert not any(k.startswith("ML-KEM-768") for k in res.failed)
