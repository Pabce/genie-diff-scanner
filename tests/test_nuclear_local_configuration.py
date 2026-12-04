"""LocalFGM's SRC-dependent sigma load-time gate across public and raw inputs."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import pytest

from genie_diff_scanner.core.contracts import Current, Interaction, Measure, Parameter, Target
from genie_diff_scanner.core.nuclear_input import resolve_nuclear
from genie_diff_scanner.core.prediction_adapter import compile_prediction, scalar_prediction
from genie_diff_scanner.models import nuclear_general as nuclear, nuclear_map, nuclear_measure
from test_nuclear_input import fixture, node


LOCAL = 'genie::LocalFGM'
SRC = 'SRC-Fraction'
SIGMA = 'SRC-Ermv-sigma'
VARS = {
    'LFG-MomentumMax': 'pmax', 'LFG-MomentumCutOff': 'cutoff',
    SRC: 'src', SIGMA: 'sigma', 'SRC-Ermv-C': 'center',
}
REGISTRY = {
    'LFG-MomentumMax': 1., 'LFG-MomentumCutOff': .6537,
    'LFG-MomentumDependentErmv': False, 'LFG-ForcePositiveErmv': False,
    'LFG-UseMBDistForNegativeErmv': False, 'FermiMomentumTable': 'Default',
    SRC: .2, SIGMA: .1,
}
NUCLEUS = nuclear.Target(12,6,True)


def test_local_xml_config_rejects_nonpositive_sigma_for_positive_src_without_mb(tmp_path):
    choice = nuclear_map.Selection(nuclear_map.Algorithm(LOCAL,'Default'),'NuclearModel')
    with pytest.raises(ValueError,match='SRC-Ermv-sigma'):
        nuclear_map.resolve_child(choice,dict(REGISTRY,**{SIGMA:0.}),NUCLEUS)
    zero_src = nuclear_map.resolve_child(choice,dict(REGISTRY,**{SRC:0.,SIGMA:-.1}),NUCLEUS)
    assert zero_src.parameters.src_removal_sigma==-.1

    graph = fixture(tmp_path)
    graph['global']['registry'].update({SRC:.2,SIGMA:0.})
    with pytest.raises(ValueError,match='SRC-Ermv-sigma'):
        resolve_nuclear(graph,target=NUCLEUS)


def test_live_sigma_is_checked_even_without_a_selected_derivative_or_mb(tmp_path):
    graph = fixture(tmp_path)
    graph['integral'] = node('LocalFGM',REGISTRY,VARS)
    resolved = resolve_nuclear(graph,target=NUCLEUS)
    defaults = dict(resolved.parameter_defaults)
    reaction=Interaction(14,Current.CC,Target(NUCLEUS.pdg,12,6),'QEL',2112)
    manifest=dict(schema_version=1,algorithm=LOCAL,configuration='Default',
                  reference_profile='LocalFGM resolved native load-time controls',parameters=defaults)
    registry=tuple(Parameter(LOCAL,'Default',key,activity='inactive' if key=='sigma' else 'active')
                   for key in defaults)
    model=compile_prediction(manifest,interaction=reaction,observable='moment',coordinates=('radius',),
        measure=Measure((),'1','per_nucleus',kind='total'),free_parameters=('pmax',),
        fine=lambda p,row:scalar_prediction(p['pmax']*row[0]),registry=registry,
        parameter_validator=resolved.validate_parameters)

    assert model.evaluate(defaults,[[.8]]).total[0]==.8
    for run in (model.evaluate,model.jacobian):
        with pytest.raises(ValueError,match='SRC-Ermv-sigma'):
            run(dict(defaults,sigma=0.),[[.8]])
    allowed = dict(defaults,src=0.,sigma=0.)
    assert model.evaluate(allowed,[[.8]]).total[0]==.8
    assert jnp.all(jnp.isfinite(model.jacobian(allowed,[[.8]])))

    @jax.jit
    def raw(src,sigma):
        child=resolved.rebind(dict(defaults,src=src,sigma=sigma))
        return nuclear_measure.conditional_rule(child,.8,mass=.939565413,order=4)

    assert raw(.2,.1).valid
    assert not raw(.2,0.).valid
    assert raw(0.,-.1).valid


def test_legacy_localfgm_compiled_entrypoint_checks_dormant_override():
    from genie_diff_scanner.core import compile_model
    from test_heading04_localfgm import OBSERVABLE, _profile

    manifest = _profile()
    defaults = manifest['parameters']
    defaults.update({'SRC-Ermv-C':.12, SIGMA:.1})
    reaction = Interaction(14,Current.CC,Target(NUCLEUS.pdg,12,6),'QEL',2112)
    model = compile_model(manifest,interaction=reaction,observable=OBSERVABLE,free_parameters=())
    assert SIGMA in model.inactive_parameters
    with pytest.raises(ValueError,match='SRC-Ermv-sigma'):
        model.evaluate(dict(defaults,**{SIGMA:0.}),[[12.]])
    defaults[SIGMA] = 0.
    with pytest.raises(ValueError,match='SRC-Ermv-sigma'):
        compile_model(manifest,interaction=reaction,observable=OBSERVABLE,free_parameters=())
