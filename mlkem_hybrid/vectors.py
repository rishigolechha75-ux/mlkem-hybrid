"""Download and run official known-answer tests.

Sources (fetched at runtime, cached under ``data/``, never committed):

* NIST ACVP-Server ``gen-val/json-files`` for FIPS 203 (keyGen and
  encapDecap internal projections). These are the vectors NIST's
  Cryptographic Algorithm Validation Program uses. US Government work,
  public domain.
* The X-Wing Internet-Draft repository (``spec/test-vectors.json``) for the
  hybrid combiner.
"""

from __future__ import annotations

import json
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import hybrid, kem
from .params import get_params

ACVP_BASE = "https://raw.githubusercontent.com/usnistgov/ACVP-Server/master/gen-val/json-files"
SOURCES = {
    "acvp_keygen.json": f"{ACVP_BASE}/ML-KEM-keyGen-FIPS203/internalProjection.json",
    "acvp_encapdecap.json": f"{ACVP_BASE}/ML-KEM-encapDecap-FIPS203/internalProjection.json",
    "xwing_vectors.json": "https://raw.githubusercontent.com/dconnolly/draft-connolly-cfrg-xwing-kem/main/spec/test-vectors.json",
}
DEFAULT_CACHE = Path(__file__).resolve().parent.parent / "data"


def fetch(name: str, cache_dir: Path = DEFAULT_CACHE) -> object:
    """Return the parsed JSON for one source, downloading it into ``cache_dir`` once."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / name
    if not path.exists():
        with urllib.request.urlopen(SOURCES[name], timeout=60) as resp:  # noqa: S310 (fixed https URL)
            path.write_bytes(resp.read())
    return json.loads(path.read_text())


@dataclass
class KatResult:
    """Pass/fail counts per (parameter set, function)."""

    passed: Counter = field(default_factory=Counter)
    failed: Counter = field(default_factory=Counter)
    failures: list = field(default_factory=list)

    def record(self, key: str, ok: bool, case: str) -> None:
        (self.passed if ok else self.failed)[key] += 1
        if not ok:
            self.failures.append(case)

    @property
    def total(self) -> int:
        return sum(self.passed.values()) + sum(self.failed.values())

    @property
    def total_passed(self) -> int:
        return sum(self.passed.values())


def _h(x: str) -> bytes:
    return bytes.fromhex(x)


def run_acvp(cache_dir: Path = DEFAULT_CACHE, limit_per_group: int | None = None) -> KatResult:
    """Run every ACVP ML-KEM group: keyGen, encapsulation, decapsulation and both key checks."""
    res = KatResult()
    keygen = fetch("acvp_keygen.json", cache_dir)
    for group in keygen["testGroups"]:
        params = get_params(group["parameterSet"])
        for t in group["tests"][:limit_per_group]:
            kp = kem.keygen_internal(_h(t["d"]), _h(t["z"]), params)
            ok = kp.ek == _h(t["ek"]) and kp.dk == _h(t["dk"])
            res.record(f"{params.name} keyGen", ok, f"keyGen tg{group['tgId']} tc{t['tcId']}")

    ed = fetch("acvp_encapdecap.json", cache_dir)
    for group in ed["testGroups"]:
        params = get_params(group["parameterSet"])
        fn = group["function"]
        for t in group["tests"][:limit_per_group]:
            case = f"{fn} tg{group['tgId']} tc{t['tcId']}"
            if fn == "encapsulation":
                K, c = kem.encaps_internal(_h(t["ek"]), _h(t["m"]), params)
                ok = K == _h(t["k"]) and c == _h(t["c"])
            elif fn == "decapsulation":
                ok = kem.decaps_internal(_h(t["dk"]), _h(t["c"]), params) == _h(t["k"])
            elif fn == "encapsulationKeyCheck":
                ok = kem.check_encapsulation_key(_h(t["ek"]), params) == t["testPassed"]
            elif fn == "decapsulationKeyCheck":
                ok = kem.check_decapsulation_key(_h(t["dk"]), params) == t["testPassed"]
            else:  # pragma: no cover - future ACVP functions
                continue
            res.record(f"{params.name} {fn}", ok, case)
    return res


def run_xwing(cache_dir: Path = DEFAULT_CACHE) -> KatResult:
    """Check key generation, encapsulation and decapsulation against the X-Wing draft vectors."""
    res = KatResult()
    for i, t in enumerate(fetch("xwing_vectors.json", cache_dir)):
        sk, pk = hybrid.generate_keypair_derand(_h(t["seed"]))
        ss, ct = hybrid.encapsulate_derand(pk, _h(t["eseed"]))
        ok = (sk == _h(t["sk"]) and pk == _h(t["pk"]) and ct == _h(t["ct"]) and ss == _h(t["ss"])
              and hybrid.decapsulate(ct, sk) == ss)
        res.record("X-Wing", ok, f"xwing vector {i}")
    return res
