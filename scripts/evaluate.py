"""Reproducible evaluation: correctness, interoperability, noise margin and performance.

    python scripts/evaluate.py            # default size (~2-3 minutes on a laptop)
    python scripts/evaluate.py --quick    # smoke-test size, used in CI

Writes reports/results.json, reports/RESULTS.md and charts in reports/.
Every number in README.md is copied from reports/results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlkem_hybrid import hybrid, kem, kpke, reference, vectors  # noqa: E402
from mlkem_hybrid.params import ML_KEM_512, ML_KEM_768, ML_KEM_1024, Q  # noqa: E402
from mlkem_hybrid.polynomial import ntt, poly_mul, schoolbook_mul_numpy  # noqa: E402

ALL = [ML_KEM_512, ML_KEM_768, ML_KEM_1024]
REPORTS = ROOT / "reports"
# FIPS 203 Table 1: decryption failure probability per parameter set (log2).
SPEC_DFR_LOG2 = {"ML-KEM-512": -138.8, "ML-KEM-768": -164.8, "ML-KEM-1024": -174.8}


def timeit(fn, reps: int, warmup: int = 3) -> dict:
    """Median and p90 wall time in microseconds over ``reps`` calls."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - t0) / 1000)
    samples.sort()
    return {"median_us": round(statistics.median(samples), 1),
            "p90_us": round(samples[int(0.9 * (len(samples) - 1))], 1), "reps": reps}


# ---------------------------------------------------------------------------

def correctness() -> dict:
    acvp = vectors.run_acvp()
    xw = vectors.run_xwing()
    return {
        "acvp": {"passed": acvp.total_passed, "total": acvp.total,
                 "by_group": {k: {"passed": acvp.passed[k], "failed": acvp.failed[k]}
                              for k in sorted(set(acvp.passed) | set(acvp.failed))},
                 "failures": acvp.failures},
        "xwing": {"passed": xw.total_passed, "total": xw.total, "failures": xw.failures},
    }


def interop(trials: int) -> dict:
    """Cross-implementation agreement on random keys and messages."""
    from cryptography.hazmat.primitives.asymmetric import mlkem as native
    from kyber_py import ml_kem as kyber

    out = {}
    pure = {512: kyber.ML_KEM_512, 768: kyber.ML_KEM_768, 1024: kyber.ML_KEM_1024}
    for p in ALL:
        other = pure[p.k * 256]
        bad = 0
        for _ in range(trials):
            d, z, m = os.urandom(32), os.urandom(32), os.urandom(32)
            ek, dk = other._keygen_internal(d, z)
            mine = kem.keygen_internal(d, z, p)
            K, c = kem.encaps_internal(ek, m, p)
            bad += (mine.ek, mine.dk) != (ek, dk) or (K, c) != other._encaps_internal(ek, m) \
                or kem.decaps(mine.dk, c, p) != other.decaps(dk, c)
        out[f"{p.name} vs kyber-py"] = {"trials": trials, "mismatches": int(bad)}
    for p, cls in [(ML_KEM_768, native.MLKEM768PrivateKey), (ML_KEM_1024, native.MLKEM1024PrivateKey)]:
        bad = 0
        for _ in range(trials):
            d, z = os.urandom(32), os.urandom(32)
            mine = kem.keygen_internal(d, z, p)
            theirs = cls.from_seed_bytes(d + z)
            K1, c1 = theirs.public_key().encapsulate()
            K2, c2 = kem.encaps(mine.ek, p)
            bad += theirs.public_key().public_bytes_raw() != mine.ek \
                or kem.decaps(mine.dk, c1, p) != K1 or theirs.decapsulate(c2) != K2
        out[f"{p.name} vs cryptography (OpenSSL)"] = {"trials": trials, "mismatches": int(bad)}
    return out


def noise(trials: int) -> dict:
    """Measured decryption noise |w - m*q/2| over random K-PKE encryptions vs the q/4 threshold."""
    out = {}
    threshold = Q / 4
    for p in ALL:
        maxima = []
        failures = 0
        for i in range(trials):
            if i % 100 == 0:
                kp = kem.keygen(p)
                dk_pke = kp.dk[: 384 * p.k]
            m = os.urandom(32)
            c = kpke.encrypt(kp.ek, m, os.urandom(32), p)
            failures += kpke.decrypt(dk_pke, c, p) != m
            maxima.append(kpke._noise_budget(dk_pke, c, m, p))
        out[p.name] = {
            "trials": trials, "decryption_failures": int(failures),
            "max_noise": int(max(maxima)), "mean_max_noise": round(float(np.mean(maxima)), 1),
            "threshold_q_over_4": threshold,
            "worst_margin_fraction": round(1 - max(maxima) / threshold, 3),
            "spec_failure_probability_log2": SPEC_DFR_LOG2[p.name],
            "per_trial_max": maxima,
        }
    return out


def performance(scale: float) -> dict:
    from cryptography.hazmat.primitives.asymmetric import mlkem as native
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from kyber_py import ml_kem as kyber

    n_ours, n_pure, n_native = max(5, int(300 * scale)), max(3, int(30 * scale)), max(20, int(2000 * scale))
    res = {"kem": {}, "hybrid": {}, "arithmetic": {}}

    pure = {512: kyber.ML_KEM_512, 768: kyber.ML_KEM_768, 1024: kyber.ML_KEM_1024}
    native_cls = {768: native.MLKEM768PrivateKey, 1024: native.MLKEM1024PrivateKey}
    for p in ALL:
        row = {}
        kp = kem.keygen(p)
        K, c = kem.encaps(kp.ek, p)
        row["this repo (NumPy)"] = {
            "keygen": timeit(lambda: kem.keygen(p), n_ours),
            "encaps": timeit(lambda: kem.encaps(kp.ek, p), n_ours),
            "decaps": timeit(lambda: kem.decaps(kp.dk, c, p), n_ours)}
        o = pure[p.k * 256]
        ek, dk = o.keygen()
        _, c2 = o.encaps(ek)
        row["kyber-py (pure Python)"] = {
            "keygen": timeit(o.keygen, n_pure, 1),
            "encaps": timeit(lambda: o.encaps(ek), n_pure, 1),
            "decaps": timeit(lambda: o.decaps(dk, c2), n_pure, 1)}
        if p.k * 256 in native_cls:
            cls = native_cls[p.k * 256]
            sk = cls.generate()
            pk = sk.public_key()
            _, c3 = pk.encapsulate()
            row["cryptography (OpenSSL, C)"] = {
                "keygen": timeit(cls.generate, n_native),
                "encaps": timeit(pk.encapsulate, n_native),
                "decaps": timeit(lambda: sk.decapsulate(c3), n_native)}
        res["kem"][p.name] = row

    sk_h, pk_h = hybrid.generate_keypair()
    _, ct_h = hybrid.encapsulate(pk_h)
    res["hybrid"]["X-Wing (this repo ML-KEM + OpenSSL X25519)"] = {
        "keygen": timeit(hybrid.generate_keypair, n_ours),
        "encaps": timeit(lambda: hybrid.encapsulate(pk_h), n_ours),
        "decaps": timeit(lambda: hybrid.decapsulate(ct_h, sk_h), n_ours)}
    xa, xb = X25519PrivateKey.generate(), X25519PrivateKey.generate()
    xb_pub = xb.public_key()
    res["hybrid"]["X25519 only (OpenSSL)"] = {
        "keygen": timeit(X25519PrivateKey.generate, n_native),
        "exchange": timeit(lambda: xa.exchange(xb_pub), n_native)}

    rng = np.random.default_rng(0)
    f, g = rng.integers(0, Q, 256), rng.integers(0, Q, 256)
    fl, gl = f.tolist(), g.tolist()
    batch = rng.integers(0, Q, (64, 256))
    ar = res["arithmetic"]
    ar["NTT scalar Python (1 poly)"] = timeit(lambda: reference.ntt_ref(fl), n_ours)
    ar["NTT NumPy (1 poly)"] = timeit(lambda: ntt(f), n_ours)
    t = timeit(lambda: ntt(batch), n_ours)
    ar["NTT NumPy (batch of 64, per poly)"] = {**t, "median_us": round(t["median_us"] / 64, 2),
                                                "p90_us": round(t["p90_us"] / 64, 2)}
    ar["polymul schoolbook scalar Python"] = timeit(lambda: reference.schoolbook_mul_ref(fl, gl), max(3, n_pure // 3), 1)
    ar["polymul NTT scalar Python"] = timeit(lambda: reference.poly_mul_ntt_ref(fl, gl), n_pure)
    ar["polymul schoolbook NumPy convolve"] = timeit(lambda: schoolbook_mul_numpy(f, g), n_ours)
    ar["polymul NTT NumPy"] = timeit(lambda: poly_mul(f, g), n_ours)
    return res


def sizes() -> dict:
    out = {p.name: {"public_key": p.ek_size, "secret_key": p.dk_size, "ciphertext": p.ct_size,
                    "shared_secret": 32} for p in ALL}
    out["X25519"] = {"public_key": 32, "secret_key": 32, "ciphertext": 32, "shared_secret": 32}
    out["X-Wing hybrid"] = {"public_key": hybrid.PK_SIZE, "secret_key": hybrid.SK_SIZE,
                            "ciphertext": hybrid.CT_SIZE, "shared_secret": 32}
    return out


# ---------------------------------------------------------------------------

def charts(results: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"this repo (NumPy)": "#257de0", "kyber-py (pure Python)": "#f47230",
              "cryptography (OpenSSL, C)": "#00b894"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    made = []

    kem768 = results["performance"]["kem"]["ML-KEM-768"]
    ops = ["keygen", "encaps", "decaps"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    width = 0.26
    for i, (impl, col) in enumerate(colors.items()):
        if impl not in kem768:
            continue
        vals = [kem768[impl][op]["median_us"] for op in ops]
        xs = np.arange(len(ops)) + (i - 1) * width
        ax.bar(xs, vals, width - 0.02, color=col, label=impl)
        for x, v in zip(xs, vals):
            ax.text(x, v * 1.12, f"{v:,.0f}", ha="center", fontsize=8, color="#333333")
    ax.set_yscale("log")
    ax.set_xticks(range(len(ops)), ops)
    ax.set_ylabel("median latency, microseconds (log scale)")
    ax.set_title("ML-KEM-768 latency by implementation")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(top=ax.get_ylim()[1] * 4)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(REPORTS / "latency_mlkem768.png", dpi=150)
    plt.close(fig)
    made.append("latency_mlkem768.png")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, (name, row) in zip(axes, results["noise"].items()):
        ax.hist(row["per_trial_max"], bins=np.arange(0, 900, 10), color="#257de0")
        ax.axvline(row["threshold_q_over_4"], color="#191919", linestyle="--", linewidth=1)
        ax.text(row["threshold_q_over_4"], ax.get_ylim()[1] * 0.9, " q/4 decode limit", fontsize=8)
        ax.set_xlim(0, 900)
        ax.set_title(name)
        ax.set_xlabel("max |noise| per ciphertext")
    axes[0].set_ylabel("ciphertexts")
    fig.suptitle("Decryption noise vs the q/4 threshold (larger gap = safer)")
    fig.tight_layout()
    fig.savefig(REPORTS / "noise_margin.png", dpi=150)
    plt.close(fig)
    made.append("noise_margin.png")
    return made


def markdown(results: dict) -> str:
    c = results["correctness"]
    lines = ["# Evaluation results", "", f"Generated by `scripts/evaluate.py` ({results['config']['mode']} mode).", "",
             "## Known-answer tests", "",
             f"- NIST ACVP FIPS 203: **{c['acvp']['passed']}/{c['acvp']['total']}** passed",
             f"- X-Wing draft vectors: **{c['xwing']['passed']}/{c['xwing']['total']}** passed", "",
             "| group | passed | failed |", "|---|---|---|"]
    lines += [f"| {k} | {v['passed']} | {v['failed']} |" for k, v in c["acvp"]["by_group"].items()]
    lines += ["", "## Interoperability", "", "| pairing | trials | mismatches |", "|---|---|---|"]
    lines += [f"| {k} | {v['trials']} | {v['mismatches']} |" for k, v in results["interop"].items()]
    lines += ["", "## Noise margin", "",
              "| set | trials | failures | max noise | mean max noise | q/4 | worst-case margin | spec DFR |",
              "|---|---|---|---|---|---|---|---|"]
    for k, v in results["noise"].items():
        lines.append(f"| {k} | {v['trials']} | {v['decryption_failures']} | {v['max_noise']} | {v['mean_max_noise']} "
                     f"| {v['threshold_q_over_4']} | {v['worst_margin_fraction']:.1%} | 2^{v['spec_failure_probability_log2']} |")
    lines += ["", "## Latency (median microseconds)", ""]
    for pname, row in results["performance"]["kem"].items():
        lines += [f"### {pname}", "", "| implementation | keygen | encaps | decaps |", "|---|---|---|---|"]
        for impl, ops in row.items():
            lines.append(f"| {impl} | {ops['keygen']['median_us']} | {ops['encaps']['median_us']} | {ops['decaps']['median_us']} |")
        lines.append("")
    lines += ["### Hybrid", "", "| construction | operation | median us | p90 us |", "|---|---|---|---|"]
    for impl, ops in results["performance"]["hybrid"].items():
        for op, t in ops.items():
            lines.append(f"| {impl} | {op} | {t['median_us']} | {t['p90_us']} |")
    lines += ["", "### Ring arithmetic", "", "| operation | median us |", "|---|---|"]
    lines += [f"| {k} | {v['median_us']} |" for k, v in results["performance"]["arithmetic"].items()]
    lines += ["", "## Wire sizes (bytes)", "", "| scheme | public key | secret key | ciphertext |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['public_key']} | {v['secret_key']} | {v['ciphertext']} |" for k, v in results["sizes"].items()]
    env = results["environment"]
    lines += ["", "## Environment", "", f"- {env['machine']}, {env['system']}, Python {env['python']}, "
              f"NumPy {env['numpy']}, cryptography {env['cryptography']}, kyber-py {env['kyber_py']}", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes for CI")
    args = ap.parse_args()
    scale = 0.05 if args.quick else 1.0
    REPORTS.mkdir(exist_ok=True)
    import cryptography
    from importlib.metadata import version

    t0 = time.time()
    results = {
        "config": {"mode": "quick" if args.quick else "full", "interop_trials": 10 if args.quick else 100,
                   "noise_trials": 100 if args.quick else 20000},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "cryptography": cryptography.__version__, "kyber_py": version("kyber-py"),
                        "machine": platform.machine(), "system": platform.system()},
    }
    print("correctness ..."); results["correctness"] = correctness()
    print("interop ..."); results["interop"] = interop(results["config"]["interop_trials"])
    print("noise ..."); results["noise"] = noise(results["config"]["noise_trials"])
    print("performance ..."); results["performance"] = performance(scale)
    results["sizes"] = sizes()
    results["elapsed_seconds"] = round(time.time() - t0, 1)

    out_dir = REPORTS if not args.quick else REPORTS / "quick"
    out_dir.mkdir(exist_ok=True)
    if not args.quick:
        results["charts"] = charts(results)
    for row in results["noise"].values():  # keep the JSON small: a histogram instead of every sample
        counts, edges = np.histogram(row.pop("per_trial_max"), bins=np.arange(0, 851, 50))
        row["histogram_bins_of_50"] = {f"{int(lo)}-{int(lo) + 49}": int(n) for lo, n in zip(edges[:-1], counts)}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    (out_dir / "RESULTS.md").write_text(markdown(results))
    print(markdown(results))
    ok = (results["correctness"]["acvp"]["failures"] == [] and results["correctness"]["xwing"]["failures"] == []
          and all(v["mismatches"] == 0 for v in results["interop"].values()))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
