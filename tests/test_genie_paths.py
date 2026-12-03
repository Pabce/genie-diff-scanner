"""GENIE tree lookup: explicit directory, then DIFF_XSEC_GENIE_ROOT, then the development checkout; never $GENIE."""
from pathlib import Path

from diff_xsec.genie_paths import DEFAULT_GENIE_ROOT, genie_config_root, genie_data_root

VARIABLES = ("DIFF_XSEC_GENIE_CONFIG", "DIFF_XSEC_GENIE_DATA", "DIFF_XSEC_GENIE_ROOT")


def test_default(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GENIE", "/somewhere/else")
    assert genie_config_root() == DEFAULT_GENIE_ROOT / "config"
    assert genie_data_root() == DEFAULT_GENIE_ROOT / "data"


def test_root_then_explicit(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DIFF_XSEC_GENIE_ROOT", "/eos/genie-ref")
    assert genie_config_root() == Path("/eos/genie-ref/config")
    assert genie_data_root() == Path("/eos/genie-ref/data")
    monkeypatch.setenv("DIFF_XSEC_GENIE_DATA", "/other/data")
    assert genie_data_root() == Path("/other/data")
    assert genie_config_root() == Path("/eos/genie-ref/config")
