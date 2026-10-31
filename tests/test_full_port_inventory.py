"""Inventory integrity checks: no physics is inferred from discovery."""
import json
from pathlib import Path

import pytest

from diff_xsec.inventory.ledger import (read_candidates, tune_candidates,
                                       verify_planning_identity, sha256)
from diff_xsec.inventory.native import atomic_json, checked_checkpoint


def test_native_tune_name_controls_parent_directory():
    planning = dict(configuration_directories=["config/G24_20i", "config/G24_20j"],
                    tune_directories=["config/G24_20i/G24_20i_06_22c",
                                      "config/G24_20j/G24_20i_06_22c"])
    rows = tune_candidates(planning)
    assert len(rows) == 3
    assert rows[-1]["directory"] == "config/G24_20i/G24_20i_06_22c"
    assert rows[-1]["mismatched_parent_occurrences"] == ["config/G24_20j/G24_20i_06_22c"]
    assert rows[-1]["nominal_tune_state"] == "unreviewed"
    assert rows[-1]["xml_variation_state"] == "unreviewed"


def test_missing_matching_tune_directory_remains_unresolved():
    rows = tune_candidates(dict(configuration_directories=[],
        tune_directories=["config/G24_20j/G24_20i_06_22c"]))
    assert rows[0]["directory"] is None
    assert rows[0]["discovery"] == "unresolved_native_directory"


def test_optional_and_computed_reads_not_lost_or_declared_active():
    text = '''void Model::LoadConfig() {
      GetParamDef("optional", value, std::max(1., 2.));
      GetParam(key.str(), other);
      // GetParam("comment_only", other);
      GetParamVect("coefficients", coefficients);
    }'''
    rows = read_candidates(text, "src/Model.cxx")
    assert len(rows) == 3
    assert rows[0]["optional_xml_read"]
    assert rows[0]["default_expression"] == "std::max(1., 2.)"
    assert rows[0]["default_value"] is None
    assert rows[1]["literal_key"] is None
    assert rows[2]["call"] == "GetParamVect"
    assert all(r["runtime_activity"] == "unreviewed" for r in rows)


def test_planning_identity_detects_dirty_source(tmp_path):
    path = tmp_path / "Model.cxx"
    path.write_text("reference")
    hashes = {path.name: sha256(path)}
    assert verify_planning_identity(tmp_path, hashes) == 1
    path.write_text("changed")
    with pytest.raises(ValueError, match="Planning source identity changed"):
        verify_planning_identity(tmp_path, hashes)


def test_checkpoint_rejects_identity_and_content_drift(tmp_path):
    output = tmp_path / "native.json"
    output.write_text("{}")
    atomic_json(tmp_path / "receipt.json", dict(input_identity="locked", outputs={output.name: sha256(output)}))
    assert checked_checkpoint(tmp_path, "locked")["input_identity"] == "locked"
    with pytest.raises(ValueError, match="identity mismatch"):
        checked_checkpoint(tmp_path, "other")
    output.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="output mismatch"):
        checked_checkpoint(tmp_path, "locked")


def test_committed_ledger_accounts_for_pinned_classes_and_no_promotion():
    root = Path(__file__).resolve().parents[1]
    planning = json.loads((root / "audit/full-port-plan-2026-10-31/work-packages.json").read_text())
    path = root / "audit/full-port-execution-2026-10-31/inventory"
    capabilities = json.loads((path / "capabilities.json").read_text())
    assert {r["native_class"] for r in capabilities} == {r["name"] for r in planning["candidates"]}
    assert len(capabilities) == 55
    assert all(r["states"]["forward"] == "unreviewed" for r in capabilities)
    dispositions = {r["native_class"]: r["disposition"] for r in capabilities}
    assert dispositions["MartiniEricsonChanfrayMarteauMECPXSec2016"] == "native_placeholder"
    assert dispositions["EvtLibPXSec"] == "total_only"
    assert dispositions["DummyHNLPXSec"] == "outside_inclusive_scope"
    assert len(json.loads((path / "tunes.json").read_text())) == 86
