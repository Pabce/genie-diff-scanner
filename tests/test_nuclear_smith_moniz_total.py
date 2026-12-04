import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad
from genie_diff_scanner.core.contracts import Prediction,Status
from genie_diff_scanner.models import nuclear_smith_moniz_total as model,nuclear_smith_moniz as sm
from genie_diff_scanner.models.nuclear_general import Target
from test_nuclear_smith_moniz_q2 import independent
from test_nuclear_smith_moniz_total_geometry import independent_roots

M=sm.Medium(.939565413,.938272081,11.1748631,.1056583745,.221,.025)
MR=10.2540193;SPEC=sm.Spec(Target(12,6,True),14)


def child(p,m,s,e,q,nu,**kwargs):
    q,nu=jnp.broadcast_arrays(q,nu);value=jnp.ones_like(q)
    return Prediction(value[None],jnp.zeros_like(value,dtype=jnp.int32)[None],jnp.full_like(value,Status.UNQUALIFIED,dtype=jnp.int32)[None],jnp.full_like(value,jnp.nan)[None])


def independent_area(energy):
    x=np.array([*M,MR,energy]);limits,surfaces=independent(x)
    cuts=np.r_[limits[0],independent_roots(x,'low'),independent_roots(x,'high'),limits[1]]
    cuts=np.unique(cuts[(cuts>=limits[0])&(cuts<=limits[1])])
    def height(q):
        a,b,c,d=surfaces(q);return max(0.,min(c,d)-max(a,b))
    return sum(quad(height,a,b,epsabs=1e-12,epsrel=1e-12)[0] for a,b in zip(cuts[:-1],cuts[1:]))


def test_independent_whole_transfer_volume_and_energy_derivative(monkeypatch):
    monkeypatch.setattr(model.projection,'density',child)
    fn=jax.jit(lambda e:model.integral({},M,SPEC,e,MR,q_order=32,nu_order=3,momentum_order=2).total)
    e=.8;expected=independent_area(e);value=float(fn(e))
    np.testing.assert_allclose(value,expected,rtol=3e-11,atol=2e-13)
    derivative=float(jax.jit(jax.grad(fn))(e))
    for h in (1e-5,3e-6):
        fd=(independent_area(e+h)-independent_area(e-h))/(2*h)
        np.testing.assert_allclose(derivative,fd,rtol=2e-7,atol=2e-9)


def test_invalid_and_below_threshold_zero(monkeypatch):
    monkeypatch.setattr(model.projection,'density',child)
    fn=lambda e:model.integral({},M,SPEC,e,MR,q_order=2,nu_order=2,momentum_order=2)
    bad=fn(jnp.inf);assert bad.value_status[0]==Status.INVALID_INPUT and jnp.isnan(bad.values[0])
    zero=fn(.01);assert zero.value_status[0]==Status.PHYSICAL_ZERO and zero.total==0
    assert jax.grad(lambda e:fn(e).total)(.01)==0


def test_opening_tie_only_affects_the_total_at_the_opening(monkeypatch):
    monkeypatch.setattr(model.projection, 'density', child)
    threshold = model.opening.threshold(M, MR)
    assert threshold.valid and 0 < threshold.value < .8
    def statuses(tie):
        monkeypatch.setattr(model.opening, 'threshold', lambda medium, residual: threshold._replace(tie=tie))
        def at(energy):
            return model.integral({}, M, SPEC, energy, MR, q_order=4, nu_order=2, momentum_order=2)
        energies = jnp.asarray([threshold.value/2, threshold.value, .8])
        return jax.lax.map(at, energies)

    regular, tied = statuses(False), statuses(True)
    np.testing.assert_array_equal(tied.value_status, regular.value_status)
    np.testing.assert_array_equal(tied.gradient_status, regular.gradient_status)
    assert tied.gradient_status[1, 0] == Status.UNDEFINED_DERIVATIVE
    assert tied.gradient_status[0, 0] != Status.UNDEFINED_DERIVATIVE
    assert tied.gradient_status[2, 0] != Status.UNDEFINED_DERIVATIVE


def test_invalid_and_signed_child_status_cannot_disappear(monkeypatch):
    def invalid(p,m,s,e,q,nu,**kwargs):
        r=child(p,m,s,e,q,nu);return r._replace(value_status=jnp.full_like(r.value_status,Status.INVALID_INPUT))
    monkeypatch.setattr(model.projection,'density',invalid)
    bad=model.integral({},M,SPEC,.01,MR,q_order=2,nu_order=2,momentum_order=2)
    assert bad.value_status[0]==Status.INVALID_INPUT and jnp.isnan(bad.values[0])
    def signed(p,m,s,e,q,nu,**kwargs):
        r=child(p,m,s,e,q,nu);return r._replace(value_status=jnp.full_like(r.value_status,Status.UNQUALIFIED))
    monkeypatch.setattr(model.projection,'density',signed)
    rejected=model.integral({},M,SPEC,.8,MR,q_order=2,nu_order=2,momentum_order=2)
    assert rejected.value_status[0]==Status.UNQUALIFIED and jnp.isnan(rejected.values[0])


def test_lab_bin_outer_corners_preserve_area_and_moving_energy_edge(monkeypatch):
    monkeypatch.setattr(model.projection,'density',child)
    energy=.8
    e_low,e_high=.62,.66
    c_low,c_high=.62,.69
    prediction=lambda hi:model.integral({},M,SPEC,energy,MR,q_order=12,
        nu_order=4,momentum_order=2,energy_bin=(e_low,hi),
        cosine_bin=(c_low,c_high)).total
    value,edge=jax.jit(jax.value_and_grad(prediction))(e_high)
    jacobian=lambda e:2*energy*np.sqrt((e-M.lepton_mass)*(e+M.lepton_mass))
    expected=quad(jacobian,e_low,e_high,epsabs=1e-14)[0]*(c_high-c_low)
    np.testing.assert_allclose(value,expected,rtol=3e-12)
    np.testing.assert_allclose(edge,jacobian(e_high)*(c_high-c_low),rtol=3e-10)


def test_common_lab_bin_amplitude_and_removal_operators_against_native_stencils():
    import json
    from pathlib import Path

    import pytest

    from genie_diff_scanner.core.compiled import Numerics,compile_model
    from genie_diff_scanner.core.contracts import Current,Interaction,Target as InteractionTarget

    root=Path(__file__).resolve().parents[1]
    base=root/'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves'
    lab=base/'smith-moniz-finite-native-v2/order-24/A12-probe14/native.jsonl'
    check=base/'smith-moniz-lab-bin-gradients-v1'
    if not lab.exists() or not (check/'summary.json').exists():
        pytest.skip('Linked native lab-bin fixture not staged')
    with lab.open() as handle:
        meta,row=map(json.loads,[next(handle),next(handle)])
    p={k:v['value'] for group in ('registry','elastic_registry','axial_registry')
       for k,v in meta[group].items() if k in sm.PARAMETER_KEYS}
    p['FermiMomentumTable::Default::n@Pdg=1000060120']=row['resolved_fermi_momentum']
    removal='RFG-NucRemovalE@Pdg=1000060120'
    p[removal]=row['resolved_binding_energy']
    selected=('QEL-CC-XSecScale','QEL-Ma',removal)
    manifest=dict(schema_version=1,algorithm='genie::SmithMonizQELCCPXSec',
        configuration='Dipole',reference_profile='linked-native-C12-lab-box',assets=[],parameters=p,
        selectors={'UseParametrization':False,'FermiMomentumTable':'Default',
                   'FormFactorsAlg':'genie::LwlynSmithFFCC/Dipole',
                   'ElasticFormFactorsModel':'genie::BBA07ELFormFactorsModel/Default',
                   'AxialFormFactorModel':'genie::DipoleAxialFormFactorModel/Default'},
        constants={k:meta[k] for k in sm.Constants._fields},
        medium={**{k:row[k] for k in sm.Medium._fields[:4]},'residual_mass':MR},
        fermi_cell={'target_pdg':1000060120,'species':'n'},removal_key=removal)
    interaction=Interaction(14,Current.CC,InteractionTarget(1000060120,12,6),'QEL',2112)
    compiled=compile_model(manifest,interaction=interaction,observable='outgoing_lepton_bin',
                           numerics=Numerics(order=12,relative_tolerance=3e-7),free_parameters=selected)
    x=jnp.asarray([[.8,.62,.66,.62,.69]])
    pred=compiled.evaluate(p,x)
    assert pred.value_status[0,0]==Status.OK and pred.gradient_status[0,0]==Status.OK
    names=json.loads((check/'identity.json').read_text())['parameters']
    fd=[json.loads((check/f'coordinate-{names.index(key):02d}/check-1.json').read_text())['native']
        for key in selected]
    jac=compiled.jacobian(p,x)
    np.testing.assert_allclose(jac,[fd],rtol=3e-8)
    direction=jnp.asarray([.3,-.7,.4])
    _,jvp=compiled.jvp(p,x,direction)
    _,vjp=compiled.vjp(p,x,jnp.asarray([.55]))
    np.testing.assert_allclose(jvp,jac@direction,rtol=3e-10)
    np.testing.assert_allclose(vjp,.55*jac[0],rtol=3e-10)


def test_checked_zexp_medium_columns_use_adaptive_native_geometry_stencils():
    from itertools import islice
    import json
    from pathlib import Path

    from genie_diff_scanner.core.compiled import Numerics, compile_model
    from genie_diff_scanner.core.contracts import Current, Interaction, Target
    from genie_diff_scanner.models import nuclear_smith_moniz as model

    root = Path(__file__).resolve().parents[1]
    audit = root/'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves'
    seed = audit/'smith-moniz-heavy-presets-v1/ZExp/native-q512-nu96/native.jsonl'
    summary = audit/'smith-moniz-adaptive-native-v1/geometry/summary.json'
    if not seed.is_file() or not summary.is_file():
        import pytest
        pytest.skip('Linked adaptive Smith–Moniz geometry stencils unavailable')
    with seed.open() as stream:
        meta, row = map(json.loads,islice(stream,2))
    native = json.loads(summary.read_text())
    ff = model.FormFactors(axial_model='ZExp')
    n = 'FermiMomentumTable::Default::n@Pdg=1000060120'
    removal = 'RFG-NucRemovalE@Pdg=1000060120'
    parameters = {key:item['value'] for group in ('registry','elastic_registry','axial_registry')
                  for key,item in meta[group].items() if key in ff.parameter_keys}
    parameters.update({n:row['resolved_fermi_momentum'],removal:row['resolved_binding_energy']})
    manifest = dict(schema_version=1,algorithm='genie::SmithMonizQELCCPXSec',configuration='ZExp',
        reference_profile='C12 native adaptive owning geometry',parameters=parameters,assets=[],
        selectors={'FermiMomentumTable':'Default','UseParametrization':False,
                   'FormFactorsAlg':'genie::LwlynSmithFFCC/ZExp',
                   'ElasticFormFactorsModel':'genie::BBA07ELFormFactorsModel/Default',
                   'AxialFormFactorModel':'genie::ZExpAxialFormFactorModel/Default',
                   'QEL-Kmax':4,'QEL-Q4limit':True},
        medium={key:row[key] for key in (*model.Medium._fields[:4],'residual_mass')},
        constants={key:meta[key] for key in model.Constants._fields},
        fermi_cell={'target_pdg':1000060120,'species':'n'},removal_key=removal)
    interaction = Interaction(14,Current.CC,Target(1000060120,12,6),'QEL',2112)
    compiled = compile_model(manifest,interaction=interaction,observable='regular_density_total',
        free_parameters=(n,removal),numerics=Numerics(order=24,relative_tolerance=3e-6))
    x = jnp.asarray([[row['energy']]])
    columns = compiled.jacobian(parameters,x)[0]
    assert native['passed'] and len(native['stencils'])==4
    for check in native['stencils']:
        index = 0 if check['key'].startswith('KF@') else 1
        error = abs(columns[index]-check['native'])*parameters[(n,removal)[index]]/row['value']
        assert error < 3e-6


def test_exact_heavy_opening_preserves_zero_and_marks_gradient_boundary(monkeypatch):
    from genie_diff_scanner.models.nuclear_smith_moniz_threshold import threshold

    monkeypatch.setattr(model.projection, 'density', child)

    @jax.jit
    def at_threshold(offset):
        opening = threshold(M, MR)
        energy = opening.value + offset
        return model.integral({}, M, SPEC, energy, MR, q_order=4, nu_order=4,
                              momentum_order=2)

    below = at_threshold(-1e-7)
    opening = at_threshold(0.)
    assert below.value_status[0] == opening.value_status[0] == Status.PHYSICAL_ZERO
    assert below.total == opening.total == 0.
    assert below.gradient_status[0] == Status.UNQUALIFIED
    assert opening.gradient_status[0] == Status.UNDEFINED_DERIVATIVE


def test_inactive_equal_lower_bounds_preserve_differentiable_zero(monkeypatch):
    monkeypatch.setattr(model.projection, 'density', child)
    spec = sm.Spec(Target(4, 2, True), 16)

    @jax.jit
    def below(kf, removal):
        medium = sm.Medium(.939565413, .938272081, 3.7273793, 1.77686, kf, removal)
        return model.integral({}, medium, spec, 2.25, 2.8083915,
                              q_order=2, nu_order=2, momentum_order=2)

    zero = below(.4269127651060424, .0022132243882313496)
    assert zero.value_status[0] == Status.PHYSICAL_ZERO and zero.total == 0
    assert zero.gradient_status[0] == Status.UNQUALIFIED


def test_backward_forward_lab_partition_matches_independent_outgoing_energy_measure(monkeypatch):
    # Integrate a constant d²sigma/dQ²dnu using the laboratory energy as
    # the outer coordinate. The Fermi and residual-mass bounds become Q² limits.
    monkeypatch.setattr(model.projection,'density',child)
    energy=.8
    def volume(edge,binding):
        mi,mf,mt,ml,kf,_=M
        effective=np.hypot(mi,kf)-binding
        invariant=effective**2-kf**2
        def width(ep):
            nu=energy-ep
            momentum=np.sqrt(max(0.,ep**2-ml**2))
            center=2*effective*nu-mf**2+invariant
            square=center+kf**2+nu**2
            if square<=0.:return 0.
            half=2*kf*np.sqrt(square)
            lower=max(2*energy*(ep-edge*momentum)-ml**2,center+2*kf**2-half,0.)
            upper=min(2*energy*(ep+momentum)-ml**2,center+2*kf**2+half,
                      2*mt*nu+mt**2-(MR+mf)**2)
            return max(0.,upper-lower)
        return quad(width,ml,.45,epsabs=1e-13,epsrel=5e-11,limit=200)[0]
    def predicted(binding):
        return model.integral({},M._replace(binding_energy=binding),SPEC,energy,MR,
            q_order=12,nu_order=4,momentum_order=2,energy_bin=(M.lepton_mass,.45),cosine_bin=(-1.,0.)).total
    value,derivative=jax.jit(jax.value_and_grad(predicted))(.02)
    np.testing.assert_allclose(value,volume(0.,.02),rtol=5e-9,atol=0.)
    for step in (2e-6,6e-7):
        finite_difference=(volume(0.,.02+step)-volume(0.,.02-step))/(2*step)
        np.testing.assert_allclose(derivative,finite_difference,rtol=3e-6,atol=1e-9)
