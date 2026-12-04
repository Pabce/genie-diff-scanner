"""Check the discrete endpoint and source fill contact identities."""
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.models import nuclear_general as nuclear
from genie_diff_scanner.models import nuclear_nieves_local_shape as shape
from genie_diff_scanner.models import nuclear_qel_com as com
from genie_diff_scanner.models import nuclear_radial as radial

jax.config.update('jax_enable_x64', True)
MI, MF, ML = .939565, .938272, .105658
HBARC = .1973269804
OPTIONS = dict(initial_mass=MI, final_mass=MF, lepton_mass=ML, q2_min=0., hbarc=HBARC)
TARGET = nuclear.Target(12, 6, True)
LOCAL = SimpleNamespace(selection=SimpleNamespace(algorithm=SimpleNamespace(name='genie::LocalFGM')),
    flags=dict(momentum_dependent=False,force_positive=False,use_mb=False),
    parameters=SimpleNamespace(
    momentum=nuclear.LocalParameters(1.00037, .7, 0.), removal=.02), target=TARGET,
    spec=nuclear.HistogramSpec.at(1.00037))
SPEC = com.Spec(TARGET, 14, 'UseNuclearModel', True)
STATE = com.State(jnp.zeros(3), .02, 11.17486, 0., 0., 0., 0., 0.)


def term(value):
    return shape.ShapeTerm(value, jnp.asarray(True))


def test_live_endpoint_weights_reproduce_literal_native_endpoint_sum():
    radius = jnp.asarray(.8)
    pmax = LOCAL.parameters.momentum.pmax
    width = pmax/LOCAL.spec.nbins
    kf = float(nuclear.local_fermi_momentum(radius, TARGET, hbarc=HBARC))
    top = int(kf / (pmax/(LOCAL.spec.nbins-1)))
    moment = sum(j*j*(((j+1)*width)**3-(j*width)**3)/(3*width)
                 for j in range(1, top+1))/sum(j*j for j in range(1, top+1))
    poly = jax.jit(lambda r: shape.momentum_endpoint(
        LOCAL,STATE,SPEC,1.,r,lambda p:term(p*p),order=8,**OPTIONS))
    result = poly(radius)
    # The two remaining powers of pmax give P*dM/dP=2*M on this cell.
    assert result.valid
    np.testing.assert_allclose(result.value,3*moment,rtol=5e-13)
    zero = poly(jnp.asarray(3.0*1.4*12**(1/3)))
    assert zero.valid and zero.value==0.


def test_first_fill_includes_stationary_atom_before_moving_bin():
    index = 1
    end = 3.0*1.4*12**(1/3)
    normalization = .9
    pmax = LOCAL.parameters.momentum.pmax
    width = pmax/LOCAL.spec.nbins
    level = pmax/(LOCAL.spec.nbins-1)
    fermi = lambda r: nuclear.local_fermi_momentum(r,TARGET,hbarc=HBARC)
    roots = radial.fermi_crossings(level,TARGET,end,hbarc=HBARC)
    expected = math.fsum(
        -level/pmax*r*r*float(nuclear.density(r,TARGET))/abs(float(jax.grad(fermi)(r)))
        *(1.5*width-.5)/normalization for r in roots if 0<r<end)
    actual = jax.jit(lambda j: shape.radial_fill_jump(
        LOCAL,STATE,SPEC,1.,j,end,normalization,
        lambda radius,momentum:term(momentum),lambda radius:term(jnp.asarray(.5)),
        prior_order=4,cell_order=2,**OPTIONS))(jnp.asarray(index))
    assert actual.valid and expected>0.
    np.testing.assert_allclose(actual.value,expected,rtol=5e-12)


def test_first_shell_refinement_keeps_one_full_vertex_normalization():
    from genie_diff_scanner.models import nuclear_nieves_total as total

    update = dict(vars(LOCAL), flags=dict(momentum_dependent=False,
                                         force_positive=False, use_mb=False), model_type=1)
    child = SimpleNamespace(**update)
    cfg = total.NativeConfig(do_coulomb=False, do_rpa=False)
    controls = total.Controls()
    result = shape.refined_vertex_rule(
        child, controls, cfg, MI, regular_order=3, first_order=10)
    base = total.generated_vertex_rule(child, controls, cfg, total.Rule(radius=3), MI)
    assert result.valid
    active = np.asarray(result.weights)>0.
    assert np.count_nonzero(active)==np.count_nonzero(np.asarray(base.weights)>0.)+7
    np.testing.assert_allclose(np.sum(result.weights),1.,atol=2e-15,rtol=0.)
    # Every noncentral radius and its raw mass is preserved exactly.
    entries = np.asarray(result.weights[10:])>0.
    np.testing.assert_array_equal(np.asarray(result.radius[10:])[entries],np.asarray(base.radius)[entries])
    np.testing.assert_allclose(
        np.asarray(result.weights[10:])[entries]*result.normalization,
        np.asarray(base.weights)[entries]*base.normalization,atol=0.,rtol=3e-16)


def test_stock_shape_rejects_correlated_source_before_qualified_use():
    changed=SimpleNamespace(**dict(vars(LOCAL),parameters=SimpleNamespace(
        momentum=LOCAL.parameters.momentum._replace(src_fraction=.2),removal=.02)))
    result=shape.momentum_endpoint(changed,STATE,SPEC,1.,jnp.asarray(.8),
        lambda p:term(p*p),order=4,**OPTIONS)
    assert not result.valid
