"""End-to-end CLI tests."""

import re

from mlkem_hybrid.cli import main


def test_file_based_roundtrip(tmp_path, capsys):
    base = tmp_path / "alice"
    assert main(["keygen", "--params", "512", "--out", str(base)]) == 0
    assert (tmp_path / "alice.ek").stat().st_size == 800
    assert main(["encaps", "--params", "512", "--ek", f"{base}.ek", "--out", str(tmp_path / "m")]) == 0
    sent = re.search(r"shared key: ([0-9a-f]{64})", capsys.readouterr().out).group(1)
    assert main(["decaps", "--params", "512", "--dk", f"{base}.dk", "--ct", str(tmp_path / "m.ct")]) == 0
    got = re.search(r"shared key: ([0-9a-f]{64})", capsys.readouterr().out).group(1)
    assert sent == got


def test_handshake(capsys):
    assert main(["handshake", "--message", "hi"]) == 0
    out = capsys.readouterr().out
    assert "shared secrets match: True" in out and "'hi'" in out


def test_errors_return_nonzero(tmp_path, capsys):
    bad = tmp_path / "bad.ek"
    bad.write_bytes(b"\x00" * 5)
    assert main(["encaps", "--ek", str(bad)]) == 2
    assert main(["keygen", "--params", "999"]) == 2
    assert "error:" in capsys.readouterr().err
