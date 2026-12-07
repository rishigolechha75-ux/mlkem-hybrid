# Walkthrough: ML-KEM and a hybrid post-quantum key exchange

This document is a study guide for the project: what problem it solves, how
the code is laid out, why it is built this way, how to read the evaluation,
and what an interviewer is likely to ask.

## 1. The problem and why it matters

Almost every secure connection today agrees on a key with elliptic-curve
Diffie-Hellman (X25519 or P-256). Shor's algorithm on a large enough quantum
computer solves the discrete-log problem those rely on. Nobody has that
machine yet, but traffic recorded today can be decrypted later ("harvest now,
decrypt later"), so key exchange has to move first.

In August 2024 NIST published **FIPS 203, ML-KEM**, a key encapsulation
mechanism based on the Module Learning With Errors (MLWE) problem. Chrome,
Firefox, Cloudflare, OpenSSH and Signal have since deployed it, almost always
as a **hybrid** with X25519: if either half holds, the session key is safe.

A KEM has three operations:

- `KeyGen() -> (ek, dk)`: public encapsulation key, private decapsulation key.
- `Encaps(ek) -> (K, c)`: the sender gets a fresh 32-byte key K and a ciphertext c.
- `Decaps(dk, c) -> K`: the receiver recovers the same K.

This project implements all of it from the specification, checks it against
NIST's official vectors, and measures how it behaves.

## 2. Architecture and data flow

```
                 seed d, z                       message m (random 32 B)
                     |                                   |
   KeyGen   G(d||k) -> rho, sigma            Encaps  G(m || H(ek)) -> K, r
            A = SampleNTT(rho)   (k x k)             K-PKE.Encrypt(ek, m, r) -> c
            s, e = CBD(sigma)                         return K, c
            t = A s + e   (NTT domain)
            ek = t || rho                    Decaps  m' = K-PKE.Decrypt(dk, c)
            dk = s || ek || H(ek) || z               K', r' = G(m' || H(ek))
                                                     c' = K-PKE.Encrypt(ek, m', r')
                                                     return K' if c' == c else J(z || c)

   Hybrid (X-Wing):  SHAKE256(seed32) -> d, z, x25519_sk
                     ss = SHA3-256(ss_MLKEM || ss_X25519 || ct_X25519 || pk_X25519 || label)
```

Layers, bottom to top: ring arithmetic (`polynomial.py`, `encoding.py`,
`sampling.py`) -> K-PKE (`kpke.py`) -> ML-KEM (`kem.py`) -> hybrid
(`hybrid.py`) -> verification (`vectors.py`), CLI (`cli.py`) and evaluation
(`scripts/evaluate.py`).

## 3. File-by-file tour

| file | what to read for |
|---|---|
| `mlkem_hybrid/params.py` | The three parameter sets differ only in k (module rank), eta1/eta2 (noise width), du/dv (compression). Sizes are derived, not hard-coded. |
| `mlkem_hybrid/polynomial.py` | The heart of the speed-up. `ntt` reshapes each layer to `(blocks, 2, half)` so one butterfly layer is three vector ops. `multiply_ntts` broadcasts, so `A @ s` is one call. |
| `mlkem_hybrid/reference.py` | A deliberately naive, loop-for-loop transcription of the spec. Tests compare the NumPy code against it; benchmarks use it as the scalar baseline. |
| `mlkem_hybrid/encoding.py` | Bit packing with `np.packbits`, and exact-integer Compress/Decompress. `byte_decode` reduces d=12 values mod q, which is why the key check re-encodes and compares. |
| `mlkem_hybrid/sampling.py` | SampleNTT is rejection sampling on 12-bit chunks of SHAKE128; we squeeze 840 bytes at once and vectorise the accept test. CBD noise is "sum of eta bits minus sum of eta bits". |
| `mlkem_hybrid/kpke.py` | Module-LWE encryption. Note `A.transpose(1, 0, 2)` for A^T during encryption, and `_noise_budget`, which measures how close each ciphertext came to a decryption failure. |
| `mlkem_hybrid/kem.py` | Fujisaki-Okamoto transform, implicit rejection, and the FIPS 203 Section 7 input checks. `*_internal` functions are deterministic for the KATs. |
| `mlkem_hybrid/hybrid.py` | X-Wing: seed expansion, X25519 via `cryptography`, the SHA3 combiner, plus a tiny HKDF + AES-GCM channel. |
| `mlkem_hybrid/vectors.py` | Downloads and runs NIST ACVP and X-Wing vectors; caches in `data/`. |
| `mlkem_hybrid/cli.py` | `keygen`, `encaps`, `decaps`, `handshake`, `kat`. |
| `scripts/evaluate.py` | Everything in `reports/`. |
| `tests/` | 52 tests: arithmetic vs reference, KEM properties, interop, KATs, hybrid, CLI. |

## 4. Key design decisions and trade-offs

**NumPy batching instead of pure Python or C.** Pure Python is easiest to
read but slow; C or Rust would be fast but hides the maths behind memory
management. NumPy keeps the code close to the spec while removing the inner
loops. Result: 5.18x to 7.65x faster than the pure-Python kyber-py, but still
25x to 31x slower than OpenSSL on encaps/decaps. The lesson is that NumPy's
per-call overhead (a few microseconds) is large compared with work on 256
numbers, so it pays to batch: one NTT over 64 polynomials costs 5.62 us each
vs 25.7 us one at a time.

**int64 with `% q` after each step instead of Montgomery/Barrett reduction.**
Real implementations use 16-bit lanes and Montgomery arithmetic for speed and
constant time. Here products are at most about 3329^2 * 3329, comfortably
inside int64, so plain `%` is correct and much easier to verify.

**Keep a scalar reference.** Having two implementations that agree
(`reference.py` and `polynomial.py`) catches indexing mistakes in the
vectorised butterfly long before the KATs would, and gives a fair baseline.

**Implicit rejection rather than raising an error.** Returning a
pseudorandom key for a bad ciphertext means an attacker cannot use "did
decapsulation fail?" as an oracle. The error appears later, when the two
sides' keys do not match and the first AEAD message fails to authenticate.

**X-Wing instead of a generic combiner.** A generic KEM combiner must hash
both ciphertexts and both public keys. X-Wing argues that ML-KEM's shared key
already binds its own ciphertext and key, so only the X25519 parts need
hashing, which avoids hashing about 2.3 KB on every exchange. The trade-off
is that this argument is specific to ML-KEM; you cannot swap in another KEM
without revisiting it. Alternatives are the TLS `X25519MLKEM768` approach
(concatenate secrets, let the TLS key schedule bind the transcript) and
Signal's PQXDH.

**32-byte hybrid secret key.** X-Wing stores only the seed and re-derives
everything on decapsulation. That is why hybrid decaps (662.7 us) costs
about as much as keygen plus decaps. A server would cache the expanded key.

## 5. How the evaluation works and how to read it

`scripts/evaluate.py` runs four experiments and writes `reports/results.json`:

1. **Known-answer tests.** All 240 NIST ACVP vectors (keyGen, encapsulation,
   decapsulation including invalid ciphertexts that must trigger implicit
   rejection, and both key checks) and 3 X-Wing vectors. Pass/fail is exact
   byte equality. All pass. `tests/test_vectors.py` also shows the harness
   catches a deliberately wrong parameter.
2. **Interoperability.** 100 random trials per pairing against kyber-py (all
   sets) and against OpenSSL via `cryptography` (768, 1024): same public key
   from the same seed, and each side decapsulates the other's ciphertexts.
   0 mismatches.
3. **Noise margin.** For 20,000 encryptions per set, record the largest
   |noise| in any coefficient. Decoding works while it stays under q/4 =
   832.25. The worst seen was 347 (ML-KEM-512), a 58.3% margin. This shows
   the parameters leave plenty of room; it cannot confirm the 2^-139
   failure probability, which needs the analytical bound.
4. **Latency.** Median and p90 over many repetitions, for this repo, kyber-py
   and OpenSSL. Read ratios rather than absolute values; laptop timings vary.

The surprising row is that a single NumPy NTT multiplication (82.5 us) is
slower than NumPy's O(n^2) `convolve` (22.0 us). Big-O assumes operation cost
dominates; here call overhead does.

## 6. Likely interview questions

1. **What is a KEM and how is it different from Diffie-Hellman?**
   DH is interactive and symmetric: both sides contribute a share. A KEM is
   one-shot: the sender picks the key and encrypts it to the receiver's public
   key. Any KEM gives an authenticated-key-exchange building block; TLS 1.3
   uses the KEM view for hybrids.
2. **What hard problem does ML-KEM rely on?** Module-LWE: given A and
   t = A s + e with small s, e over the ring Z_q[X]/(X^256+1), find s. No
   efficient classical or quantum algorithm is known.
3. **Why q = 3329 and n = 256?** 256 coefficients encode a 32-byte key with
   one bit per coefficient. q = 3329 is a prime where 256 divides q - 1 = 3328
   (3328 = 13 * 256), so a primitive 256th root of unity (17) exists. A full
   NTT for X^256 + 1 would need a 512th root, which does not exist, so the
   NTT stops at 128 quadratic factors. q also fits in 12 bits, keeping keys
   compact.
4. **What is the NTT and why is it incomplete here?** It is the finite-field
   FFT, turning polynomial multiplication into point-wise products in
   O(n log n). X^256 + 1 only splits into 128 quadratics mod 3329, so
   "point-wise" means 128 degree-1 products (BaseCaseMultiply).
5. **What does compression do and why is it safe?** It rounds coefficients to
   du/dv bits, shrinking ciphertexts. The rounding error acts as extra noise;
   parameters are chosen so total noise stays under q/4 with overwhelming
   probability. Our measured worst case uses at most 41.7% of that budget
   (100% - 58.3%).
6. **Why is K-PKE not enough on its own?** It is only IND-CPA. An attacker who
   can submit modified ciphertexts and observe decryption behaviour can learn
   the secret key (key-recovery via decryption failures/reaction attacks). The
   FO transform makes it IND-CCA2.
7. **Explain implicit rejection.** On a re-encryption mismatch, return
   J(z || c) instead of failing. It removes the error oracle and still makes
   the handshake fail later because the keys differ.
8. **What does the encapsulation key check do?** It decodes the 12-bit
   coefficients and checks they were already < q (re-encoding must give the
   same bytes). Non-canonical keys could otherwise cause mismatches between
   implementations or enable malleability.
9. **Why hybrid, and why not just concatenate the two secrets?** Hybrid hedges
   against an unforeseen break of a young lattice scheme and against quantum
   attacks on X25519. A bare concatenated hash can lose security if one
   component's secret is not bound to its ciphertext; X-Wing adds ct_X and
   pk_X explicitly and relies on ML-KEM's own binding for the rest.
10. **Is this implementation constant time? What would leak?** No. Python
    integers, NumPy kernels and branches all take data-dependent time; the
    `bytes` comparison and the rejection select are best effort. Timing,
    cache and power side channels against decapsulation are exactly how
    real Kyber implementations were attacked (for example KyberSlash).
11. **How did you verify correctness?** Byte-exact NIST ACVP vectors for all
    five functions and three parameter sets, X-Wing vectors, a scalar
    reference for every arithmetic routine, and round-trip interop with two
    independent libraries.
12. **Why is your code 30x slower than OpenSSL?** NumPy dispatch overhead
    per operation on tiny arrays, int64 instead of 16-bit lanes, no SIMD
    tuning, hashing through Python objects. OpenSSL also uses Montgomery
    reduction and AVX2/NEON intrinsics.
13. **What are the sizes and how do they compare with X25519?** ML-KEM-768:
    1184-byte public key and 1088-byte ciphertext vs 32 bytes each for
    X25519. That is the practical cost of PQ key exchange: about 2.3 KB more
    per handshake, which can push TLS ClientHello past one packet.
14. **What is the decryption failure rate and what happens on failure?**
    About 2^-164.8 for ML-KEM-768. A failure means the two sides derive
    different keys and the connection fails; in theory failures leak
    information about the secret, which is why the rate must be negligible.
15. **How would you make it production-grade?** Rewrite the core in C/Rust
    with constant-time arithmetic and no secret-dependent branches or memory
    access, zeroise secrets, fuzz the decoders, run ACVP via the official
    validation process, and get it reviewed. In practice: use an existing
    validated library.

## 7. Concepts to study further

- FIPS 203, Module-Lattice-Based Key-Encapsulation Mechanism Standard:
  https://csrc.nist.gov/pubs/fips/203/final
- CRYSTALS-Kyber specification and rationale: https://pq-crystals.org/kyber/
- X-Wing: the hybrid KEM you've been looking for (paper):
  https://eprint.iacr.org/2024/039 and draft:
  https://datatracker.ietf.org/doc/draft-connolly-cfrg-xwing-kem/
- Hybrid key exchange in TLS 1.3:
  https://datatracker.ietf.org/doc/draft-ietf-tls-hybrid-design/
- Fujisaki-Okamoto transform, modular analysis (Hofheinz, Hovelmanns, Kiltz
  2017): https://eprint.iacr.org/2017/604
- Regev, On lattices, learning with errors (the original LWE paper):
  https://cims.nyu.edu/~regev/papers/qcrypto.pdf
- KyberSlash timing attacks: https://kyberslash.cr.yp.to/
- NIST ACVP ML-KEM test vectors: https://github.com/usnistgov/ACVP-Server
