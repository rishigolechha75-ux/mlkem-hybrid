"""Educational ML-KEM (FIPS 203) and hybrid X25519 + ML-KEM-768 key exchange.

NOT constant time and NOT for production use. See README.md.
"""

from .kem import KeyPair, decaps, encaps, keygen
from .params import ML_KEM_512, ML_KEM_768, ML_KEM_1024, get_params

__all__ = ["KeyPair", "keygen", "encaps", "decaps", "ML_KEM_512", "ML_KEM_768", "ML_KEM_1024", "get_params"]
__version__ = "0.1.0"
