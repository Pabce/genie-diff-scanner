"""GENIE tree lookup: explicit directory, DIFF_XSEC_GENIE_ROOT, the checkout's genie-ref/, then the development
checkout; never $GENIE."""
from pathlib import Path

from diff_xsec import genie_paths
from diff_xsec.genie_paths import DEFAULT_GENIE_ROOT, genie_config_root, genie_data_root

VARIABLES = ("DIFF_XSEC_GENIE_CONFIG", "DIFF_XSEC_GENIE_DATA", "DIFF_XSEC_GENIE_ROOT")


def _clear(monkeypatch, tmp_path):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(genie_paths, "CHECKOUT_GENIE_ROOT", tmp_path / "absent")


def test_default(monkeypatch, tmp_path):
    _clear(monkeypatch, tmp_path)
    monkeypatch.setenv("GENIE", "/somewhere/else")
    assert genie_config_root() == DEFAULT_GENIE_ROOT / "config"
    assert genie_data_root() == DEFAULT_GENIE_ROOT / "data"


def test_checkout_bundle(monkeypatch, tmp_path):
    _clear(monkeypatch, tmp_path)
    bundle = tmp_path / "genie-ref"
    (bundle / "config").mkdir(parents=True)
    monkeypatch.setattr(genie_paths, "CHECKOUT_GENIE_ROOT", bundle)
    assert genie_config_root() == bundle / "config"
    assert genie_data_root() == bundle / "data"


def test_root_then_explicit(monkeypatch, tmp_path):
    _clear(monkeypatch, tmp_path)
    monkeypatch.setenv("DIFF_XSEC_GENIE_ROOT", "/eos/genie-ref")
    assert genie_config_root() == Path("/eos/genie-ref/config")
    assert genie_data_root() == Path("/eos/genie-ref/data")
    monkeypatch.setenv("DIFF_XSEC_GENIE_DATA", "/other/data")
    assert genie_data_root() == Path("/other/data")
    assert genie_config_root() == Path("/eos/genie-ref/config")
