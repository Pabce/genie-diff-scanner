import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import transverse_enhancement as te
from genie_diff_scanner.models.elastic_form_factors import elastic_form_factors

FIXTURE=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/qel-form-factors/qualified-v1/te-fixtures.json'


def test_native_default_and_custom_map_values():
    data=json.loads(FIXTURE.read_text())
    for case in [data,*data['custom']]:
        p=case['parameters'];result=[]
        for row in data['rows']:
            a,z=(row[1]//10)%1000,(row[1]//10000)%1000
            ff=elastic_form_factors('BBA07',data['elastic_parameters'],row[5],.938272081 if row[2]==2212 else .939565413)
            result.append(te.apply(p,te.select(p,target_a=a,target_z=z),ff,row[5]).values)
        np.testing.assert_allclose(result,case['native'],rtol=3e-12,atol=2e-13)


def test_lexicographic_overlap_isotope_precedence_and_ignored_loader_keys():
    p={'MagFF_RT_A@LowA=1;HighA=419':2.,'MagFF_RT_A@LowA=12;HighA=16':9.,
       'MagFF_RT_B@LowA=1;HighA=419':.5,'MagFF_RT_A@Pdg=1000060120':4.,
       'MagFF_RT_B@Pdg=1000000010':.2,'MagFF_RT_A@LowA=01;HighA=419':8.,
       'MagFF_RT_A@LowA=1;HighA=420':8.}
    carbon=te.select(p,target_a=12,target_z=6);oxygen=te.select(p,target_a=16,target_z=8)
    assert carbon.amplitude_key=='MagFF_RT_A@Pdg=1000060120'
    assert oxygen.amplitude_key=='MagFF_RT_A@LowA=1;HighA=419'
    assert len(carbon.ignored_keys)==3
    assert te.select(p,target_a=419,target_z=139).amplitude_key=='MagFF_RT_A@LowA=1;HighA=419'
    assert te.select(p,target_a=420,target_z=140).active_keys==()


def test_zero_amplitude_has_live_gradient_zero_width_has_explicit_boundary():
    ak,bk='MagFF_RT_A@LowA=1;HighA=419','MagFF_RT_B@LowA=1;HighA=419'
    p={ak:0.,bk:.4};s=te.select(p,target_a=12,target_z=6);ff=jnp.array([1.,2.,3.,4.]);q=.2
    fn=lambda a:te.apply({**p,ak:a},s,ff,q).values
    np.testing.assert_allclose(jax.jacfwd(fn)(0.),[0,2*.5*q*np.exp(-q/.4),0,4*.5*q*np.exp(-q/.4)])
    r=te.apply({ak:5.,bk:0.},s,ff,q);assert r.valid and r.nonsmooth
    np.testing.assert_array_equal(r.values,ff)
    missing=te.apply({ak:5.},te.select({ak:5.},target_a=12,target_z=6),ff,q)
    assert missing.valid and not missing.nonsmooth
    np.testing.assert_array_equal(missing.values,ff)
    assert not te.apply({ak:-100.,bk:.4},s,ff,q).valid


def test_native_zero_amplitude_short_circuits_signed_width_overflow():
    ak,bk='MagFF_RT_A@LowA=1;HighA=11','MagFF_RT_B@LowA=1;HighA=11'
    values={ak:0.,bk:-1e-8}
    selection=te.select(values,target_a=1,target_z=1)
    bare=jnp.array([1.,2.,3.,4.])
    result=te.apply(values,selection,bare,.35)
    assert result.valid and result.nonsmooth
    np.testing.assert_array_equal(result.values,bare)
    assert not te.apply({**values,ak:1.},selection,bare,.35).valid
