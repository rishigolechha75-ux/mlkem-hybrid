# mlkem-hybrid

A from-scratch implementation of **ML-KEM** (FIPS 203, the NIST post-quantum
key encapsulation standard derived from CRYSTALS-Kyber) in Python and NumPy,
plus a **hybrid X25519 + ML-KEM-768** key exchange using the X-Wing combiner.
It is verified against the official NIST ACVP known-answer tests and the
X-Wing draft's test vectors, cross-checked against two independent
implementations, and benchmarked against both a pure-Python and an
OpenSSL-backed library.

> **Educational code. Not constant time. Do not use it to protect real data.**
> Timing depends on secret values through NumPy and the Python interpreter,
> the implicit-rejection select is only best effort, and secrets are not
> zeroised from memory. For real systems use a vetted library such as
> OpenSSL 3.5+ (exposed in Python via `cryptography`), liboqs or BoringSSL.

## Key results

All numbers are copied from [`reports/results.json`](reports/results.json)
(human-readable copy: [`reports/RESULTS.md`](reports/RESULTS.md)), produced by
`python scripts/evaluate.py` on an Apple M5 laptop (arm64, Python 3.12.14,
NumPy 2.5.5, cryptography 50.0.2 with OpenSSL 4.0.3, kyber-py 1.2.0).

**Correctness**

| check | result |
|---|---|
| NIST ACVP FIPS 203 vectors (keyGen, encapsulation, decapsulation, both key checks; 512/768/1024) | **240 / 240 passed** |
| X-Wing draft test vectors (hybrid keygen, encaps, decaps) | **3 / 3 passed** |
| Interop vs kyber-py (keys, ciphertexts, shared keys), 100 random trials per set | 0 mismatches for 512, 768, 1024 |
| Interop vs `cryptography` / OpenSSL (ek from seed, encaps both directions), 100 trials per set | 0 mismatches for 768, 1024 |

**Decryption noise** (20,000 random K-PKE encryptions per set; decoding is
correct while every coefficient's noise stays below q/4 = 832.25)

| set | failures | worst noise seen | mean of per-ciphertext max | worst-case margin left | spec failure probability |
|---|---|---|---|---|---|
| ML-KEM-512 | 0 | 347 | 216.7 | 58.3% | 2^-138.8 |
| ML-KEM-768 | 0 | 320 | 207.2 | 61.6% | 2^-164.8 |
| ML-KEM-1024 | 0 | 337 | 172.1 | 59.5% | 2^-174.8 |

Zero failures in 20,000 trials is expected and says little about a 2^-139
event on its own; the margin column is the more informative number.

**Latency, median microseconds** (ML-KEM-768)

| implementation | keygen | encaps | decaps |
|---|---|---|---|
| this repo (NumPy) | 231.9 | 299.1 | 383.4 |
| kyber-py (pure Python) | 1462.0 | 1925.3 | 2586.0 |
| cryptography (OpenSSL, C) | 39.9 | 9.6 | 14.2 |

![ML-KEM-768 latency](reports/latency_mlkem768.png)

- The vectorised NumPy version is 6.30x / 6.44x / 6.74x faster than the
  pure-Python baseline for keygen / encaps / decaps at ML-KEM-768 (5.18x to
  7.65x across all three sets).
- It is 31.2x slower than OpenSSL on encapsulation and 27.0x slower on
  decapsulation. That gap is the cost of interpreter and NumPy dispatch
  overhead on 256-element arrays; a C implementation does the whole
  operation in fewer cycles than NumPy needs to launch a handful of kernels.
- Hybrid (X-Wing) encaps costs 348.2 us vs 299.1 us for ML-KEM-768 alone.
  Hybrid decaps (662.7 us) costs about as much as hybrid keygen plus ML-KEM
  decaps (251.0 + 383.4 us) because
  X-Wing stores only a 32-byte seed as the secret key and re-derives the
  ML-KEM key pair on every decapsulation. Caching the expanded key would
  remove that; the draft allows either.

**Ring arithmetic** (one polynomial unless stated)

| operation | median us |
|---|---|
| NTT, scalar Python (spec transcription) | 73.8 |
| NTT, NumPy | 25.7 |
| NTT, NumPy, batch of 64 (per polynomial) | 5.62 |
| multiply, schoolbook O(n^2), scalar Python | 2579.2 |
| multiply, via NTT, scalar Python | 249.9 |
| multiply, schoolbook, NumPy `convolve` | 22.0 |
| multiply, via NTT, NumPy | 82.5 |

An honest negative result: for a **single** multiplication in NumPy, the
O(n^2) schoolbook product through `np.convolve` (one C call) beats the
O(n log n) NTT path (three transforms, about 20 small array operations). The
NTT still wins inside ML-KEM because keys are stored in NTT form, and
batching makes each transform cheap: a batch of 64 NTTs costs 5.62 us per
polynomial vs 25.7 us one at a time. In scalar Python, where the operation
count dominates, NTT multiplication is 10.3x faster than schoolbook.

**Wire sizes (bytes)**

| scheme | public key | secret key | ciphertext |
|---|---|---|---|
| ML-KEM-512 | 800 | 1632 | 768 |
| ML-KEM-768 | 1184 | 2400 | 1088 |
| ML-KEM-1024 | 1568 | 3168 | 1568 |
| X25519 | 32 | 32 | 32 |
| X-Wing hybrid | 1216 | 32 | 1120 |

## Architecture

```mermaid
flowchart TD
    subgraph ring["Ring layer: Z_q[X]/(X^256+1), q = 3329"]
        P[params.py<br/>parameter sets]
        POLY[polynomial.py<br/>batched NTT, base-case multiply]
        ENC[encoding.py<br/>ByteEncode, Compress]
        SMP[sampling.py<br/>SHA3/SHAKE, SampleNTT, CBD]
        REF[reference.py<br/>scalar spec transcription]
    end
    KPKE[kpke.py<br/>K-PKE: Module-LWE encryption, IND-CPA]
    KEM[kem.py<br/>ML-KEM: Fujisaki-Okamoto transform,<br/>implicit rejection, key checks]
    HYB[hybrid.py<br/>X-Wing: X25519 + ML-KEM-768,<br/>SHA3 combiner, HKDF + AES-GCM channel]
    VEC[vectors.py<br/>NIST ACVP + X-Wing KATs]
    CLI[cli.py<br/>keygen / encaps / decaps / handshake / kat]
    EVAL[scripts/evaluate.py<br/>reports/]

    P --> POLY --> KPKE
    ENC --> KPKE
    SMP --> KPKE
    KPKE --> KEM --> HYB
    KEM --> VEC
    HYB --> VEC
    VEC --> CLI
    HYB --> CLI
    VEC --> EVAL
    REF -. cross-check and baseline .-> EVAL
```

## How it works

1. **Ring arithmetic.** Polynomials are int64 arrays whose last axis has 256
   coefficients; any leading axes are a batch, so a module vector is
   `(k, 256)` and the public matrix is `(k, k, 256)`. The number-theoretic
   transform follows FIPS 203 Algorithms 9-10 but runs each butterfly layer as
   three whole-array operations by reshaping the coefficients into
   `(blocks, 2, half)`. Because 512 does not divide q - 1 = 3328, there is
   no 512th root of unity and the NTT is incomplete: it stops at 128 degree-1 pieces, and multiplication in the NTT
   domain is 128 small "base-case" products.
2. **K-PKE** is Module-LWE encryption: the public key is `t = A s + e` for
   small secret `s` and error `e`. A ciphertext hides each message bit at 0 or
   about q/2 under fresh noise and is compressed to `du` / `dv` bits per
   coefficient. Decryption subtracts `s^T u` and rounds.
3. **ML-KEM** wraps K-PKE in the Fujisaki-Okamoto transform. The encryption
   randomness is derived from the message, so decapsulation can re-encrypt
   and compare. A mismatch returns `J(z || c)`, a pseudorandom key, instead
   of an error ("implicit rejection"), which turns a CPA-secure scheme into a
   CCA-secure one.
4. **Hybrid (X-Wing).** One 32-byte seed is expanded with SHAKE256 into the
   ML-KEM seeds and an X25519 scalar. Encapsulation runs both, and the final
   key is `SHA3-256(ss_M || ss_X || ct_X || pk_X || "\./" "/^\")`. An
   attacker has to break both X25519 and ML-KEM to learn it.
5. **Channel demo.** The CLI's `handshake` command derives AES-256-GCM keys
   from the hybrid secret with HKDF-SHA256, bound to the transcript, and sends
   one authenticated message.

## Setup, run, test

```bash
~/.local/bin/uv venv --python 3.12 .venv     # or: python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt          # runtime only: requirements.txt

python -m pytest -v                          # 52 tests; downloads test vectors once into data/
python -m mlkem_hybrid kat                   # run the 240 ACVP + 3 X-Wing vectors
python -m mlkem_hybrid handshake             # hybrid key exchange + one encrypted message
python -m mlkem_hybrid keygen --params 768 --out alice
python -m mlkem_hybrid encaps --params 768 --ek alice.ek --out msg
python -m mlkem_hybrid decaps --params 768 --dk alice.dk --ct msg.ct
python scripts/evaluate.py                   # full evaluation, about 40 s; --quick for a smoke test
```

The full evaluation uses 100 interop trials per pairing, 20,000 noise trials
per parameter set, 300 timing repetitions for this repo, 30 for kyber-py and
2,000 for OpenSSL. Raise `interop_trials` / `noise_trials` in
`scripts/evaluate.py` for tighter statistics. Latency numbers vary by a few
percent between runs on a laptop.

## Data sources

Test vectors are downloaded at runtime into `data/` (git-ignored), never
committed:

- NIST ACVP-Server, `gen-val/json-files/ML-KEM-keyGen-FIPS203` and
  `ML-KEM-encapDecap-FIPS203` (`internalProjection.json`):
  https://github.com/usnistgov/ACVP-Server. Work of the US Government,
  public domain.
- X-Wing Internet-Draft repository, `spec/test-vectors.json`:
  https://github.com/dconnolly/draft-connolly-cfrg-xwing-kem.

## Project structure

```
mlkem_hybrid/
  params.py       parameter sets and sizes (FIPS 203 Table 2)
  polynomial.py   batched NTT / inverse NTT / base-case multiply in NumPy
  reference.py    scalar, loop-for-loop transcription of the spec (cross-check + baseline)
  encoding.py     ByteEncode / ByteDecode / Compress / Decompress
  sampling.py     H, J, G, PRF, SampleNTT, SamplePolyCBD, matrix expansion
  kpke.py         K-PKE KeyGen / Encrypt / Decrypt
  kem.py          ML-KEM internal + randomised API, input checks, implicit rejection
  hybrid.py       X-Wing hybrid KEM and the HKDF + AES-GCM demo channel
  vectors.py      download + run NIST ACVP and X-Wing known-answer tests
  cli.py          command-line interface
scripts/evaluate.py   correctness, interop, noise, latency -> reports/
tests/                52 pytest tests
reports/              results.json, RESULTS.md, charts
```

## Tech stack

Python 3.12, NumPy (vectorised ring arithmetic), hashlib (SHA3 / SHAKE),
`cryptography` (X25519, HKDF, AES-GCM, and the native ML-KEM baseline),
kyber-py (independent pure-Python baseline), pytest, matplotlib, GitHub
Actions.

## Limitations

- **Not side-channel resistant.** No constant-time guarantees anywhere;
  secret-dependent memory access and timing exist in NumPy and CPython.
- No secret zeroisation, no hardened randomness handling beyond `os.urandom`.
- ML-KEM-512 has no OpenSSL baseline here because `cryptography` 50 exposes
  only ML-KEM-768 and ML-KEM-1024.
- The hybrid follows the X-Wing Internet-Draft, which is still a draft; it
  matches that repository's current vectors, not a final RFC.
- The noise experiment can show margin, not prove the 2^-139 to 2^-175
  failure bounds; those come from the scheme's analysis.
- Latency was measured on one laptop with other work running; treat ratios
  as more meaningful than absolute microseconds.

## License

MIT, see [LICENSE](LICENSE).
