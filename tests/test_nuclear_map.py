from dataclasses import replace
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_map as m,nuclear_general as n
ROOT=Path(__file__).resolve().parents[1]

def alg(name,config='Default'):return dict(name='genie::'+name,config=config)
def registry():return {'FermiMomentumTable':'Default','LFG-MomentumCutOff':.7,'SRC-Fraction':.2,'LFG-MomentumDependentErmv':False,'LFG-ForcePositiveErmv':False,'RFG-NucRemovalE@Pdg=1000060120':.025}

def test_native_routing_first_sorted_key_wins_by_charge_not_isotope():
 mapping=m.ModelMap.from_registry({'NuclearModel':alg('FGMBodekRitchie'),'NuclearModel@Pdg=1000060130':alg('SpectralFunc1d'),'NuclearModel@Pdg=1000060120':alg('LocalFGM','Correlated')})
 for a in (12,13,14):
  selected=mapping.select(n.Target(a,6));assert selected.key.endswith('1000060120');assert selected.algorithm.config=='Correlated'
 assert mapping.select(n.Target(40,18)).key=='NuclearModel'
 with pytest.raises(ValueError):m.ModelMap.from_registry({})
 with pytest.raises(ValueError):m.ModelMap.from_registry({'NuclearModel':alg('LocalFGM'),'NuclearModel@Pdg=banana':alg('LocalFGM')})

def test_missing_or_unknown_children_do_not_fallback():
 mapping=m.ModelMap.from_registry({'NuclearModel':alg('Unported')})
 with pytest.raises(NotImplementedError,match='Missing resolved child'):mapping.resolve(n.Target(12,6),{})
 with pytest.raises(NotImplementedError,match='Unported'):mapping.resolve(n.Target(12,6),{m.Algorithm('genie::Unported','Default'):registry()})

def test_resolved_local_parameters_are_live_and_measures_unchanged():
 selection=m.Selection(m.Algorithm('genie::LocalFGM','Default'),'NuclearModel');child=m.resolve_child(selection,registry(),n.Target(12,6));assert child.probability_measure=='native_histogram_bin_mass'
 def value(cutoff):
  params=child.parameters._replace(momentum=child.parameters.momentum._replace(cutoff=cutoff));return m.public_probability(replace(child,parameters=params),jnp.array([.1,.3,.5]),-1.,1.3)
 derivative=jax.jacfwd(value)(.7);fd=(value(.7+1e-6)-value(.7-1e-6))/2e-6
 np.testing.assert_allclose(derivative,fd,rtol=2e-7,atol=1e-10);assert np.max(abs(derivative))>0
 hist=n.local_histogram(child.parameters.momentum,n.local_fermi_momentum(1.3,child.target),child.spec)
 np.testing.assert_array_equal(value(.7),n.bin_probability(hist,jnp.array([.1,.3,.5])))
 assert child.keys['removal'].endswith('1000060120')
 np.testing.assert_array_equal(m.public_probability(child,jnp.array([.1,.3,.5]),jnp.array([0.,.02,.1]),1.3),1.)
 with pytest.raises(TypeError):child.keys['cutoff']='other'


def test_sampler_defects_remain_unavailable_after_routing():
 base={'FermiMomentumTable':'Default','UseRFGMomentumCutoff':True,'UseRFGRemovalE':False,'RFG-MomentumCutOff':.65}
 child=m.resolve_child(m.Selection(m.Algorithm('genie::SpectralFunc1d','Default'),'NuclearModel'),base,n.Target(13,6));assert child.model_type==0
 child.require_profile('explicit_public_shape_projection')
 with pytest.raises(NotImplementedError):child.require_profile('joint_momentum_removal')
 with pytest.raises(ValueError,match='assets'):m.public_probability(child,.1,.02,1.3)
 local=m.resolve_child(m.Selection(m.Algorithm('genie::LocalFGM','Default'),'NuclearModel'),dict(registry(),**{'LFG-UseMBDistForNegativeErmv':True}),n.Target(12,6))
 with pytest.raises(NotImplementedError):local.require_profile('joint_momentum_removal')
 local.require_profile('native_public_probability')


def test_unprovided_2d_isotope_retains_native_zero_reset_not_another_asset():
 child=m.resolve_child(m.Selection(m.Algorithm('genie::SpectralFunc','Default'),'NuclearModel'),registry(),n.Target(13,6))
 assert child.flags['native_missing_target_reset']
 assert child.probability_measure=='native_failed_generation_zero_state'
 child.require_profile('native_generated_reset_state')
 np.testing.assert_array_equal(m.public_probability(child,jnp.array([.1,.3]),.02,1.3),0.)
 with pytest.raises(NotImplementedError):child.require_profile('joint_momentum_removal')


def test_resolved_native_fixtures_route_all_children():
 directory=ROOT/'audit/full-port-execution-2026-10-31/nuclear-map/qualification-v6'
 summary=json.loads((directory/'summary.json').read_text());assert summary['passed'];assert summary['native_routing_rows']==96
 observed=set()
 for path in directory.glob('G*-*.json'):
  if path.name.endswith('receipt.json'):continue
  raw=json.loads(path.read_text());mapping=m.ModelMap.from_registry({k:v['value'] for k,v in raw['map_registry'].items()})
  for row in raw['rows']:
   selection=mapping.select(n.Target(row['a'],row['z'],row['neutron']));assert selection.algorithm==m.Algorithm.read(row['algorithm']);observed.add(selection.algorithm.name)
 assert observed=={'genie::LocalFGM','genie::FGMBodekRitchie','genie::EffectiveSF','genie::SpectralFunc','genie::SpectralFunc1d'}
