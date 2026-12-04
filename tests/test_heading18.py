"""Full HELepton, photon and H3 family status and composition regressions."""
from dataclasses import replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import Numerics, compile_model
from genie_diff_scanner.core.composition import compile_sum
from genie_diff_scanner.core.contracts import Current, Interaction, Measure, Prediction, Status, Target
from genie_diff_scanner.core.photon import PhotonNumerics
from genie_diff_scanner.core.photon_complete import CompletePhoton, DivergentPhotonFlux
from genie_diff_scanner.observables.component_flux_mixture import compile_component_flux_mixture
from genie_diff_scanner.observables.flux_mixture import compile_flux_mixture

jax.config.update('jax_enable_x64',True)
ROOT=Path(__file__).resolve().parents[1]
C12=Target(1000060120,12,6)


def manifest(model):
    spec=json.loads((ROOT/'config'/f'compiled-{model}-v1.json').read_text())
    if spec['assets']:
        path=ROOT/spec['assets']['directory']
        if not path.is_dir():
            pytest.skip('External native photon SF asset directory required')
        spec['assets']['directory']=str(path)
    return spec


def compiled(model,ctx,observable,**kwargs):
    spec=manifest(model)
    return compile_model(spec,interaction=ctx,observable=observable,**kwargs),spec['parameters']


def flux_parameters(keys,params):
    p={('physics','c',k):v for k,v in params.items()}
    p.update({('flux',0):1.,('flux',1):1.,('target','c'):1.})
    assert set(p)==set(keys)
    return p


@pytest.mark.parametrize('compile_flux',(compile_flux_mixture,compile_component_flux_mixture))
def test_signed_bin_and_continuum_pole_guard(compile_flux):
    ctx=Interaction(14,Current.CC,C12,'PhotonResonance',2212,'outgoing_pdg=-11')
    model,p=compiled('photon-res-default',ctx,'support_split_total')
    p['Q2Grid-Min']=.2
    row=[[1e5]]
    assert model.evaluate(p,row).value_status[0,0]==Status.DIVERGENT
    with pytest.raises(ValueError,match='Derivative unavailable'):
        model.jacobian(p,row)
    composed=compile_sum({'res':model},required_components=('res',),
                         parameter_bindings={'res':{k:k for k in p}})
    pred=composed.evaluate(p,row)
    assert pred.value_status[0,0]==Status.DIVERGENT
    assert np.isnan(pred.total[0])
    with pytest.raises(ValueError,match='Derivative unavailable'):
        composed.vjp(p,row,[0.])
    full=compile_flux({'c':model},required_targets=('c',),flux_knots=(0.,1e9),numerics=Numerics(2))
    # The earliest Gaussian node exceeds the high-energy exit of the pole.
    # A quadrature-node status check alone cannot see the divergent interval.
    assert min(full._nodes(4)[0])>5e7
    fp=flux_parameters(full.parameter_names,p)
    with pytest.raises(DivergentPhotonFlux) as error:
        full.evaluate(fp,[[]])
    assert error.value.status==Status.DIVERGENT
    with pytest.raises(DivergentPhotonFlux):
        full.jacobian(fp,[[]])

    binned,_=compiled('photon-res-default',ctx,'n1n2_bin')
    narrow=compile_flux({'c':binned},required_targets=('c',),flux_knots=(99500.,100500.),
                        numerics=Numerics(3,2e-6,1e-26))
    assert ('physics','c','Xsec-Wmin') in narrow.parameter_names
    assert ('physics','c','Xsec-Wmin') not in narrow.free_parameters
    fp=flux_parameters(narrow.parameter_names,p)
    bin=[[-1.,1.,0.,.09154143388466546]]
    assert narrow.evaluate(fp,bin).total[0]<0
    jac=np.asarray(narrow.jacobian(fp,bin))
    direction=np.arange(len(narrow.free_parameters))*.17-.3
    _,tangent=narrow.jvp(fp,bin,direction)
    _,pull=narrow.vjp(fp,bin,[-2.])
    np.testing.assert_allclose(tangent,jac@direction,rtol=1e-11,atol=1e-26)
    np.testing.assert_allclose(pull,-2*jac[0],rtol=1e-11,atol=1e-26)


@pytest.mark.parametrize('compile_flux',(compile_flux_mixture,compile_component_flux_mixture))
def test_flux_omits_only_proven_inactive_shared_leaf(compile_flux):
    ctx=Interaction(-12,Current.CC,C12,'GlashowResonance',native_channel='outgoing_pdg=211')
    pion,_=compiled('glres',ctx,'support_split_total')
    charged,_=compiled('glres',replace(ctx,native_channel='outgoing_pdg=13'),'support_split_total')
    opts=dict(required_targets=('pion','other'),flux_knots=(1e6,2e6),
              parameter_bindings={k:{'Xsec-Wmin':'shared'} for k in ('pion','other')})
    if compile_flux is compile_component_flux_mixture:
        # Component flux permits different native channel identities.
        a=compile_flux({'pion':pion,'other':charged},**opts)
        assert a.free_parameters[0]=='shared'
    with pytest.raises(ValueError,match='unselected dependent'):
        compile_flux({'pion':pion,'other':replace(pion,free_parameters=())},**opts)


def test_anomaly_native_frame_cut_and_total_only():
    ctx=Interaction(-13,Current.NC,C12,'AMNuGamma')
    spec=manifest('anomaly-gamma')
    spec['selectors'].update(frame='moving_hit_lab',probe_mass_GeV=.1056583745,
        hit_states={'2212':{'mass_GeV':.938272081,'momentum_GeV':[.13,-.02,.22]},
                    '2112':{'mass_GeV':.939565413,'momentum_GeV':[.12,.06,-.21]}})
    model=compile_model(spec,interaction=ctx,observable='species_sum_total')
    p=spec['parameters']; e=.43; mass=spec['selectors']['probe_mass_GeV']
    pz=np.sqrt(e**2-mass**2)
    rest=[]
    for hit in ('2212','2112'):
        state=spec['selectors']['hit_states'][hit]
        m=state['mass_GeV']; px,py,z=state['momentum_GeV']
        rest.append((e*np.sqrt(m*m+px*px+py*py+z*z)-pz*z)/m)
    norm=2.2e-41*spec['constants']['cm2_in_gev_minus2']*6*(.1*p['AMNuGamma-Gw'])**4
    expected=[norm*x**6 if x<=spec['constants']['mean_nucleon_mass']/2 else 0. for x in rest]
    np.testing.assert_allclose(model.components(p,[[e]]).values[:,0],expected,rtol=2e-14,atol=0.)
    np.testing.assert_allclose(model.jacobian(p,[[e]]),[[4*sum(expected)/p['AMNuGamma-Gw']]])
    np.testing.assert_array_equal(model.evaluate(p,[[mass/2],[1e300]]).value_status,
                                  [[Status.INVALID_INPUT,Status.PHYSICAL_ZERO]])
    with pytest.raises(NotImplementedError,match='total-only'):
        compile_model(spec,interaction=ctx,observable='n1n2_bin')


def test_h3_direct_current_and_registered_cluster_counts():
    target=Target(1000180400,40,18)
    ctx=Interaction(14,Current.EM,target,'AMNuGamma',hit_pdg=2000000202)
    spec=manifest('anomaly-gamma')
    model=compile_model(spec,interaction=ctx,observable='total')
    p=spec['parameters']; e=.25
    value=2.2e-41*spec['constants']['cm2_in_gev_minus2']*22*e**6*(.1*p['AMNuGamma-Gw'])**4
    np.testing.assert_allclose(model.evaluate(p,[[e]]).total,[value],rtol=2e-14,atol=0.)
    jac=np.asarray([[4*value/p['AMNuGamma-Gw']]])
    np.testing.assert_allclose(model.jacobian(p,[[e]]),jac,rtol=2e-14,atol=0.)
    np.testing.assert_allclose(model.jvp(p,[[e]],[.5])[1],jac[:,0]*.5,rtol=2e-14,atol=0.)
    np.testing.assert_allclose(model.vjp(p,[[e]],[-2.])[1],jac[0]*-2.,rtol=2e-14,atol=0.)
    assert model.species==(2000000202,)
    spec['selectors']['assume_free_nucleon']=True
    free=compile_model(spec,interaction=ctx,observable='total',free_parameters=())
    assert free.measure.normalization=='per_nucleon'
    assert free.point_coordinates==('hit_cluster_rest_energy_GeV',)
    assert 'dinucleon rest frame' in free.measure.support_description
    np.testing.assert_allclose(free.evaluate(p,[[e]]).total,[value/22],rtol=2e-14,atol=0.)
    assert free.jacobian(p,[[e]]).shape==(1,0)
    spec['selectors']['assume_free_nucleon']=False
    with pytest.raises(ValueError,match='requires NC'):
        compile_model(spec,interaction=replace(ctx,hit_pdg=None),observable='species_sum_total')



@pytest.mark.parametrize('compile_flux',(compile_flux_mixture,compile_component_flux_mixture))
def test_h3_flux_partitions_two_narrow_massive_cutoff_crossings(compile_flux):
    ctx=Interaction(13,Current.NC,C12,'AMNuGamma',hit_pdg=2212)
    spec=manifest('anomaly-gamma')
    cutoff=spec['constants']['mean_nucleon_mass']/2
    mass=.1056583745
    hit_mass=.938272081
    transverse=cutoff/(mass*(1+1e-6))
    px=float(hit_mass*np.sqrt(transverse**2-1))
    pz=hit_mass*5.
    spec['selectors'].update(frame='moving_hit_lab',probe_mass_GeV=mass,
        hit_states={'2212':{'mass_GeV':hit_mass,'momentum_GeV':[px,0.,pz]}})
    op=compile_model(spec,interaction=ctx,observable='total')
    knots=(mass,2.)
    gamma=np.sqrt(hit_mass**2+px**2+pz**2)/hit_mass
    v=pz/hit_mass
    separation=np.sqrt(cutoff**2-(transverse*mass)**2)
    left,right=((gamma*cutoff+sign*v*separation)/transverse**2 for sign in (-1,1))
    # Both unsplit Gauss rules see only zero for this short interior interval.
    for order in (2,4):
        z=np.polynomial.legendre.leggauss(order)[0]
        assert np.min((knots[0]+knots[1]+np.diff(knots)[0]*z)/2)>right
    flux=compile_flux({'c':op},required_targets=('c',),flux_knots=knots,
                      numerics=Numerics(2,2e-7,1e-30))
    np.testing.assert_allclose(flux.breaks,(mass,left,right,2.),rtol=1e-12)
    params=spec['parameters']
    p=flux_parameters(flux.parameter_names,params)
    z,w=np.polynomial.legendre.leggauss(32)
    energy=(left+right+(right-left)*z)/2
    rest=gamma*energy-v*np.sqrt((energy-mass)*(energy+mass))
    coefficient=2.2e-41*spec['constants']['cm2_in_gev_minus2']*6*(.1*params['AMNuGamma-Gw'])**4
    expected=coefficient*np.dot(w,rest**6)*(right-left)/(2*(knots[1]-knots[0]))
    np.testing.assert_allclose(flux.evaluate(p,[[]]).total,[expected],rtol=2e-10,atol=0.)
    jac=flux.jacobian(p,[[]])
    np.testing.assert_allclose(jac[0,0],4*expected/params['AMNuGamma-Gw'],rtol=2e-10,atol=0.)
    with pytest.raises(ValueError,match='below the declared probe mass'):
        compile_flux({'c':op},required_targets=('c',),flux_knots=(.01,2.))



def test_coherent_physical_opening_and_literal_bare_chart():
    from genie_diff_scanner.core.photon import COHERENT
    from genie_diff_scanner.models.photon_coherent_full import threshold
    ctx=Interaction(11,Current.CC,C12,'PhotonCoherent')
    model,p=compiled('photon-coh',ctx,'d3Sigma_dn1dn2dn3')
    _,_,opening=threshold(C12,11,COHERENT)
    points=[[opening,.3,.4,.2],[1e5,.3,.4,.2],[1e5,.3,.4,1.]]
    r=model.evaluate(p,points)
    np.testing.assert_array_equal(r.value_status,[[Status.PHYSICAL_ZERO,Status.OK,Status.PHYSICAL_ZERO]])
    assert model.jacobian(p,points).shape==(3,0)
    bare=replace(ctx,target=Target(11,0,0,'electron'))
    literal,p=compiled('photon-coh',bare,'literal_native_density')
    assert literal.evaluate(p,[points[1]]).value_status[0,0]==Status.UNQUALIFIED


def test_glres_literal_bare_count_and_outgoing_endpoint():
    ctx=Interaction(-12,Current.CC,Target(11,0,0,'electron'),'GlashowResonance',
                    native_channel='outgoing_pdg=13')
    point,p=compiled('glres',ctx,'d2Sigma_dn1dn2')
    literal,_=compiled('glres',ctx,'literal_native_density')
    row=[[6.32e6,-.4,.6]]
    assert point.evaluate(p,row).total[0]>0
    assert literal.evaluate(p,row).total[0]==0
    assert point.evaluate(p,[[6.32e6,-.4,0.]]).value_status[0,0]==Status.UNQUALIFIED


@pytest.mark.parametrize('compile_flux',(compile_flux_mixture,compile_component_flux_mixture))
def test_flux_boundary_depends_on_requested_derivative(compile_flux):
    interaction=Interaction(14,Current.CC,C12,'test')
    def kernel(p,x):
        return x[:,0]+1+jnp.maximum(p['cut'],0.)
    def prediction(p,x):
        status=jnp.zeros((1,len(x)),dtype=int)
        return Prediction(kernel(p,x)[None,:],status,status,jnp.zeros_like(status,dtype=float))
    model=CompletePhoton('test','test','exact piecewise polynomial',interaction,'total',('energy_GeV',),
        Measure((),'GeV^-2','per_nucleus',kind='total'),('cut',),('cut',),kernel,
        numerics=PhotonNumerics(),prediction_kernel=prediction,
        tie_columns=lambda p,x:jnp.broadcast_to(p['cut']==0,(len(x),1)))
    opts=dict(required_targets=('c',),flux_knots=(1.,2.),numerics=Numerics(2))
    key=('physics','c','cut')
    p={key:0.,('flux',0):1.,('flux',1):1.,('target','c'):1.}
    empty=compile_flux({'c':model},free_parameters=(),**opts)
    assert empty.jacobian(p,[[]]).shape==(1,0)
    np.testing.assert_array_equal(empty.jvp(p,[[]],[])[1],[0.])
    assert empty.vjp(p,[[]],[1.])[1].shape==(0,)
    experimental=compile_flux({'c':model},free_parameters=(('flux',0),),**opts)
    np.testing.assert_allclose(experimental.jacobian(p,[[]]),[[-1/12]],rtol=2e-14)
    selected=compile_flux({'c':model},free_parameters=(key,),**opts)
    with pytest.raises(ValueError,match='Derivative unavailable'):
        selected.jacobian(p,[[]])


def test_literal_fixed_angle_fibre_can_diverge_without_angular_measure():
    ctx=Interaction(-12,Current.CC,C12,'GlashowResonance',native_channel='outgoing_pdg=11')
    ordinary,p=compiled('glres',ctx,'dSigma_dn1')
    literal,_=compiled('glres',ctx,'literal_native_n2_integral')
    x=[[6.32e6,1.]]
    assert ordinary.evaluate(p,x).value_status[0,0]==Status.PHYSICAL_ZERO
    assert literal.evaluate(p,x).value_status[0,0]==Status.DIVERGENT
    with pytest.raises(ValueError,match='Derivative unavailable'):
        literal.jacobian(p,x)


def test_asymmetric_spline_gives_distinct_one_sided_pole_disposition():
    from genie_diff_scanner.core.photon import BORN
    from genie_diff_scanner.models.photon_res_full import prediction
    from genie_diff_scanner.numerics.genie_spline import prepare
    spline=prepare([.125,.25,.5,.75,1.],[0.,1.,0.,1.,1.])
    params={'Xsec-Wmin':0.,'Q2Grid-Min':.25,'XGrid-Min':0.}
    opts=dict(hit_mass=1.,outgoing_mass=.1,outgoing_pdg=-13,probe_pdg=14,
              constants=BORN,count=1)
    full=prediction(spline,params,.5,**opts)
    assert full.value_status[0]==Status.DIVERGENT
    # Here x_p=1/2 and x(n2=1/2)=1/2 exactly. The left segment has
    # a nonzero limit, while the right segment is proportional to x-x_p.
    right=prediction(spline,params,.5,bounds=((-1.,1.),(.5,1.)),**opts)
    assert right.value_status[0]==Status.OK
    assert np.isfinite(right.total)
    left=prediction(spline,params,.5,bounds=((-1.,1.),(0.,.5)),**opts)
    assert left.value_status[0]==Status.DIVERGENT


def test_literal_coherent_uses_explicit_hash_and_has_empty_xml_space():
    spec=manifest('photon-coh')
    ctx=Interaction(14,Current.CC,C12,'PhotonCoherent')
    with pytest.raises(ValueError,match='arithmetic asset'):
        compile_model(spec,interaction=ctx,observable='literal_native_density')
    config=json.loads((ROOT/'config/compiled-photon-coh-literal-v1.json').read_text())
    asset=config['assets']['literal_born']
    path=ROOT/asset['path']
    if not path.exists():
        pytest.skip('Local pinned system arithmetic asset has not been built')
    asset['path']=str(path)
    model=compile_model(config,interaction=ctx,observable='literal_native_density')
    x=[[1e5,.2,.4,.6]]
    assert model.evaluate({},x).value_status[0,0]==Status.OK
    assert model.jacobian({},x).shape==(1,0)
    asset['sha256']='0'*64
    with pytest.raises(ValueError,match='hash mismatch'):
        compile_model(config,interaction=ctx,observable='literal_native_density')


def test_point_xml_derivative_survives_a_smooth_cubic_knot(monkeypatch):
    from genie_diff_scanner.core import photon_complete
    from genie_diff_scanner.core.photon import HIT_MASSES
    from genie_diff_scanner.numerics.genie_spline import prepare
    ctx=Interaction(14,Current.CC,C12,'PhotonResonance',2212,'outgoing_pdg=-11')
    knots=[.125,.25,.5,.75,1.]
    model_spec=manifest('photon-res-default')
    energy=1e5
    p={**model_spec['parameters'],'Q2Grid-Min':energy*HIT_MASSES[2212]}
    x=[[energy,.2,0.]]
    for values,status in (([1.,2.,3.,4.,5.],Status.OK),([1.,2.,0.,4.,5.],Status.UNDEFINED_DERIVATIVE)):
        spline=prepare(knots,values)
        monkeypatch.setattr(photon_complete,'_res_tables',lambda _: {(2212,14):spline})
        op=compile_model(model_spec,interaction=ctx,observable='d2Sigma_dn1dn2',
                         free_parameters=('Q2Grid-Min',))
        assert op.evaluate(p,x).gradient_status[0,0]==status
        if status==Status.OK:
            h=1e-5*p['Q2Grid-Min']
            hi=op.evaluate({**p,'Q2Grid-Min':p['Q2Grid-Min']+h},x).total
            lo=op.evaluate({**p,'Q2Grid-Min':p['Q2Grid-Min']-h},x).total
            np.testing.assert_allclose(op.jacobian(p,x)[:,0],(hi-lo)/(2*h),rtol=2e-8)


def test_direct_factory_branches_follow_source_not_generator():
    spec=manifest('glres')
    ctx=Interaction(-12,Current.CC,C12,'GlashowResonance',native_channel='outgoing_pdg=-11')
    positron=compile_model(spec,interaction=ctx,observable='literal_native_density')
    electron=compile_model(spec,interaction=replace(ctx,native_channel='outgoing_pdg=11'),
                           observable='literal_native_density')
    x=[[1e5,-.7,.45]]
    p=spec['parameters']
    assert positron.evaluate(p,x).total[0]!=electron.evaluate(p,x).total[0]
    assert positron.free_parameters==()
    # Exact native backward endpoint passes equality of the phase bound.
    np.testing.assert_allclose(positron.evaluate(p,[[.03,-1.,.3]]).total,
                               [4.010024894065474e-15],rtol=2e-8)
    pi0=compile_model(spec,interaction=replace(ctx,native_channel='outgoing_pdg=111'),
                      observable='support_split_total')
    assert pi0.free_parameters==('Xsec-Wmin',)
    assert pi0.evaluate(p,[[1e5]]).value_status[0,0]==Status.OK
    pi0_slice=compile_model(spec,interaction=replace(ctx,native_channel='outgoing_pdg=111'),
                            observable='dSigma_dn1')
    assert np.isfinite(pi0_slice.jacobian(p,[[1e5,-.7]])).all()
    with pytest.raises(NotImplementedError,match='process predicate'):
        compile_model(spec,interaction=replace(ctx,current=Current.EM),observable='literal_native_density')

    henuel=manifest('henuel')
    direct=replace(ctx,probe_pdg=-11,current=Current.EM,native_channel='outgoing_pdg=12')
    op=compile_model(henuel,interaction=direct,observable='support_split_total')
    assert op.evaluate({},[[1e5]]).value_status[0,0]==Status.OK
    with pytest.raises(NotImplementedError,match='process predicate'):
        compile_model(henuel,interaction=replace(direct,probe_pdg=-14,current=Current.CC),
                      observable='literal_native_density')
    unusual=replace(direct,native_channel='outgoing_pdg=321')
    with pytest.raises(ValueError,match='resolved PDG mass'):
        compile_model(henuel,interaction=unusual,observable='literal_native_density')
    henuel['selectors']['direct_outgoing_mass_GeV']=.493600
    tagged=compile_model(henuel,interaction=unusual,observable='literal_native_density')
    assert tagged.evaluate({},x).value_status[0,0]<=Status.PHYSICAL_ZERO
