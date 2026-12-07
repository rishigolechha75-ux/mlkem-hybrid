"""ML-KEM parameter sets (FIPS 203, Section 8, Table 2).

Every ML-KEM variant shares the same ring R_q = Z_q[X]/(X^256 + 1) with
q = 3329. The variants differ only in the module rank ``k`` (how many ring
elements make up a vector), the width of the centred binomial noise
(``eta1``, ``eta2``) and how aggressively ciphertexts are compressed
(``du``, ``dv``).
"""

from __future__ import annotations

from dataclasses import dataclass

Q = 3329          # the prime modulus
N = 256           # polynomial degree
ZETA = 17         # primitive 256-th root of unity mod q
N_INV_128 = 3303  # 128^-1 mod q, the scaling factor of the inverse NTT


@dataclass(frozen=True)
class ParameterSet:
    """One ML-KEM security level."""

    name: str
    k: int
    eta1: int
    eta2: int
    du: int
    dv: int

    @property
    def ek_size(self) -> int:
        """Encapsulation (public) key size in bytes: 384k + 32."""
        return 384 * self.k + 32

    @property
    def dk_size(self) -> int:
        """Decapsulation (private) key size in bytes: 768k + 96."""
        return 768 * self.k + 96

    @property
    def ct_size(self) -> int:
        """Ciphertext size in bytes: 32(du*k + dv)."""
        return 32 * (self.du * self.k + self.dv)


ML_KEM_512 = ParameterSet("ML-KEM-512", k=2, eta1=3, eta2=2, du=10, dv=4)
ML_KEM_768 = ParameterSet("ML-KEM-768", k=3, eta1=2, eta2=2, du=10, dv=4)
ML_KEM_1024 = ParameterSet("ML-KEM-1024", k=4, eta1=2, eta2=2, du=11, dv=5)

PARAMETER_SETS = {p.name: p for p in (ML_KEM_512, ML_KEM_768, ML_KEM_1024)}


def get_params(name: str) -> ParameterSet:
    """Look up a parameter set by name, accepting e.g. ``768`` or ``ML-KEM-768``."""
    key = name if name.startswith("ML-KEM-") else f"ML-KEM-{name}"
    try:
        return PARAMETER_SETS[key]
    except KeyError:
        raise ValueError(f"unknown parameter set {name!r}; choose from {sorted(PARAMETER_SETS)}") from None
