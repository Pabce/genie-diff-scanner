"""The XML resolver must reproduce GENIE's file and parameter precedence."""
import pytest

from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT, resolve_tune

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")


def test_tuned_overlay_wins_over_root_file():
    tuned = resolve_tune("G18_10a_02_11a")
    baseline = resolve_tune("G18_10a_00_000")
    assert tuned.common("QuasiElastic")["QEL-Ma"] == pytest.approx(0.961242)
    assert baseline.common("QuasiElastic")["QEL-Ma"] == pytest.approx(0.99)


def test_algorithm_precedence_tunable_named_default_common():
    tune = resolve_tune("G18_10a_02_11a")
    alg, config = tune.model("RES-CC")
    assert (alg, config) == ("genie::BergerSehgalRESPXSec2014", "NoPauliBlock")
    seen = tune.algorithm(alg, config)
    # Tunable set of CommonParam.xml overrides the algorithm's own Default value of 1.0
    assert seen["RES-CC-XSecScale"] == pytest.approx(0.877255)
    assert seen["RES-Ma"] == pytest.approx(1.065047)
    # named set over Default set
    assert seen["XSec-Integrator"] == "genie::ReinSehgalRESXSecFast/NoPauliBlock"
    # Default set of the algorithm
    assert seen["RES-Zeta"] == pytest.approx(0.76338)
    # a CommonParam set the algorithm lists (NonResBackground)
    assert seen["Wcut"] == pytest.approx(1.927862)


def test_generator_list_and_models():
    tune = resolve_tune("G18_10a_02_11a")
    generators = tune.generators()
    assert len(generators) == 18 and {"QEL-CC", "MEC-NC", "DIS-CC-CHARM", "QEL-CC-LAMBDA"} <= set(generators)
    assert tune.model("QEL-CC") == ("genie::NievesQELCCPXSec", "Dipole")
    assert tune.nuclear_model(1000060120) == ("genie::LocalFGM", "Default")


@pytest.mark.parametrize("name, qel, nuclear", [
    ("AR23_20i_00_000", ("genie::NievesQELCCPXSec", "ZExp"), ("genie::LocalFGM", "SpectralFunctionLikeWithCorrelation")),
    ("G21_11a_00_000", ("genie::HybridXSecAlgorithm", "SuSAv2-QEL"), ("genie::LocalFGM", "Default")),
    ("G18_02a_02_11b", ("genie::LwlynSmithQELCCPXSec", "Dipole"), ("genie::FGMBodekRitchie", "Default")),
])
def test_other_tunes_resolve(name, qel, nuclear):
    tune = resolve_tune(name)
    assert tune.model("QEL-CC") == qel
    assert tune.nuclear_model() == nuclear


def test_unknown_tune_is_an_error():
    with pytest.raises(FileNotFoundError):
        resolve_tune("G18_10a_99_999")
