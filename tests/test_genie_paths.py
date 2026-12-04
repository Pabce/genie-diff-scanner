"""GENIE tree lookup: explicit directory, GENIE_DIFF_SCANNER_GENIE_ROOT, then the checkout's genie-ref/; never $GENIE."""
from pathlib import Path

from genie_diff_scanner import genie_paths
from genie_diff_scanner.genie_paths import genie_config_root, genie_data_root

VARIABLES = ("GENIE_DIFF_SCANNER_GENIE_CONFIG", "GENIE_DIFF_SCANNER_GENIE_DATA", "GENIE_DIFF_SCANNER_GENIE_ROOT")


def _clear(monkeypatch, tmp_path):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(genie_paths, "CHECKOUT_GENIE_ROOT", tmp_path / "absent")


def test_default(monkeypatch, tmp_path):
    _clear(monkeypatch, tmp_path)
    monkeypatch.setenv("GENIE", "/somewhere/else")
    assert genie_config_root() == tmp_path / "absent" / "config"
    assert genie_data_root() == tmp_path / "absent" / "data"


def test_checkout_bundle(monkeypatch, tmp_path):
    _clear(monkeypatch, tmp_path)
    bundle = tmp_path / "genie-ref"
    (bundle / "config").mkdir(parents=True)
    monkeypatch.setattr(genie_paths, "CHECKOUT_GENIE_ROOT", bundle)
    assert genie_config_root() == bundle / "config"
    assert genie_data_root() == bundle / "data"


def test_root_then_explicit(monkeypatch, tmp_path):
    _clear(monkeypatch, tmp_path)
    monkeypatch.setenv("GENIE_DIFF_SCANNER_GENIE_ROOT", "/eos/genie-ref")
    assert genie_config_root() == Path("/eos/genie-ref/config")
    assert genie_data_root() == Path("/eos/genie-ref/data")
    monkeypatch.setenv("GENIE_DIFF_SCANNER_GENIE_DATA", "/other/data")
    assert genie_data_root() == Path("/other/data")
    assert genie_config_root() == Path("/eos/genie-ref/config")
