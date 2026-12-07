"""Command-line interface.

    python -m mlkem_hybrid keygen  --params 768 --out alice        # writes alice.ek / alice.dk
    python -m mlkem_hybrid encaps  --params 768 --ek alice.ek --out msg   # msg.ct, prints key
    python -m mlkem_hybrid decaps  --params 768 --dk alice.dk --ct msg.ct
    python -m mlkem_hybrid handshake                                # hybrid demo, both sides
    python -m mlkem_hybrid kat                                      # run official test vectors
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import hybrid, kem, vectors
from .params import get_params

WARNING = "educational implementation: not constant time, do not use for real secrets"


def _keygen(args) -> int:
    p = get_params(args.params)
    kp = kem.keygen(p)
    Path(f"{args.out}.ek").write_bytes(kp.ek)
    Path(f"{args.out}.dk").write_bytes(kp.dk)
    print(f"{p.name}: wrote {args.out}.ek ({len(kp.ek)} B) and {args.out}.dk ({len(kp.dk)} B)")
    return 0


def _encaps(args) -> int:
    p = get_params(args.params)
    K, c = kem.encaps(Path(args.ek).read_bytes(), p)
    Path(f"{args.out}.ct").write_bytes(c)
    print(f"ciphertext: {args.out}.ct ({len(c)} B)")
    print(f"shared key: {K.hex()}")
    return 0


def _decaps(args) -> int:
    p = get_params(args.params)
    K = kem.decaps(Path(args.dk).read_bytes(), Path(args.ct).read_bytes(), p)
    print(f"shared key: {K.hex()}")
    return 0


def _handshake(args) -> int:
    print("server: generate hybrid key pair (X25519 + ML-KEM-768)")
    sk, pk = hybrid.generate_keypair()
    print(f"  public key {len(pk)} B, secret key {len(sk)} B")
    print("client: encapsulate to server public key")
    ss_c, ct = hybrid.encapsulate(pk)
    print(f"  ciphertext {len(ct)} B")
    ss_s = hybrid.decapsulate(ct, sk)
    print(f"server: decapsulate -> shared secrets match: {ss_c == ss_s}")
    c2s, _ = hybrid.derive_channel_keys(ss_c, pk + ct)
    c2s_server, _ = hybrid.derive_channel_keys(ss_s, pk + ct)
    sealed = hybrid.seal(c2s, args.message.encode(), aad=b"demo")
    print(f"client -> server: {len(sealed)} B AES-256-GCM record")
    print(f"server reads: {hybrid.open_sealed(c2s_server, sealed, aad=b'demo').decode()!r}")
    return 0 if ss_c == ss_s else 1


def _kat(args) -> int:
    acvp = vectors.run_acvp()
    for key in sorted(set(acvp.passed) | set(acvp.failed)):
        print(f"  {key:<40} {acvp.passed[key]:>3} passed {acvp.failed[key]:>3} failed")
    xw = vectors.run_xwing()
    print(f"  {'X-Wing draft vectors':<40} {xw.total_passed:>3} passed {xw.total - xw.total_passed:>3} failed")
    ok = not acvp.failures and not xw.failures
    print(f"ACVP {acvp.total_passed}/{acvp.total}, X-Wing {xw.total_passed}/{xw.total}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mlkem_hybrid", description=f"ML-KEM / hybrid KEM ({WARNING})")
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("keygen", help="generate an ML-KEM key pair")
    g.add_argument("--params", default="768")
    g.add_argument("--out", default="key")
    g.set_defaults(fn=_keygen)
    e = sub.add_parser("encaps", help="encapsulate to an encapsulation key")
    e.add_argument("--params", default="768")
    e.add_argument("--ek", required=True)
    e.add_argument("--out", default="msg")
    e.set_defaults(fn=_encaps)
    d = sub.add_parser("decaps", help="decapsulate a ciphertext")
    d.add_argument("--params", default="768")
    d.add_argument("--dk", required=True)
    d.add_argument("--ct", required=True)
    d.set_defaults(fn=_decaps)
    h = sub.add_parser("handshake", help="run a hybrid key exchange and send one encrypted message")
    h.add_argument("--message", default="hello over a post-quantum channel")
    h.set_defaults(fn=_handshake)
    k = sub.add_parser("kat", help="run NIST ACVP and X-Wing known-answer tests")
    k.set_defaults(fn=_kat)
    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
