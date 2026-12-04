from types import SimpleNamespace
import numpy as np
import pytest
from genie_diff_scanner.inference.profiled_c12 import ProfiledEvaluator,SCALE_NAMES


def test_actual_xml_bound_fit_uses_canonical_parameter_paths():
    import json
    from pathlib import Path
    from genie_diff_scanner.observables import c12
    from genie_diff_scanner.inference.fit_spec import FitSpec
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    bound=FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    evaluator=SimpleNamespace(bound=bound,data={'error_random_nb_sr_GeV':np.ones(2),'xsec_nb_sr_GeV':np.ones(2)})
    profile=ProfiledEvaluator(evaluator)
    np.testing.assert_array_equal(profile.scale_indices,[32,33,1]);assert len(profile.outer_indices)==33


def test_actual_zero_scale_respects_existing_inward_coordinate_guard():
    import json
    from pathlib import Path
    from genie_diff_scanner.observables import c12
    from genie_diff_scanner.inference.fit_spec import FitSpec
    from genie_diff_scanner.inference.native_kno import NativeKNOConstraints
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    bound=FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));guard=NativeKNOConstraints(bound)
    values=np.c_[np.eye(3),np.zeros(3)];jac=np.zeros((3,4,36))
    for channel,i in enumerate((32,33,1)):jac[:,channel,i]=values[:,channel]*bound.spec.free[i].scale
    evaluator=SimpleNamespace(bound=bound,fit_level='coarse',
        data={'error_random_nb_sr_GeV':np.ones(3),'xsec_nb_sr_GeV':np.array([-1.,2.,3.])},
        evaluate=lambda z,level,gradient=True:(values,jac))
    profile=ProfiledEvaluator(evaluator);profile.objective(guard.project(np.zeros(36)))
    assert profile.last_solution.scales[0]==0.
    assert profile.last_z[32]==guard.lower[32] and guard.check(profile.last_z)['passed']
    assert profile.receipt['scale_coordinate_nudges'][0]>0.


class SyntheticEvaluator:
    def __init__(self):
        names=('shape-0',SCALE_NAMES[2],SCALE_NAMES[0],'shape-1',SCALE_NAMES[1])
        coords=[SimpleNamespace(scale=s,lower=0. if n in SCALE_NAMES else None,upper=None,prior_mean=None,prior_sigma=None)
                for n,s in zip(names,[.2,.3,.1,.4,.2])]
        self.bound=SimpleNamespace(names=names,centers=(0.,1.,1.,0.,1.),spec=SimpleNamespace(free=coords))
        self.fit_level='coarse';self.calls=[]
        self.data={'error_random_nb_sr_GeV':np.linspace(.1,.3,15)}
        self.data['xsec_nb_sr_GeV']=self._calculate(np.array([.2,1.,-.5,-.3,.4]))[0].sum(axis=1)+.01*np.sin(np.arange(15))

    def _calculate(self,z):
        theta=np.array(self.bound.centers)+np.array([c.scale for c in self.bound.spec.free])*z
        x=np.linspace(-2,2,15);u,v=theta[[0,3]]
        a=np.stack([np.exp(-(x-u)**2),np.exp(-(x+1)**2/np.exp(v)),np.exp(-(x-1)**2)],axis=1)
        values=np.c_[a*theta[[2,4,1]],.1+.02*u*x*x]
        jac=np.zeros((15,4,5))
        jac[:,0,0]=2*(x-u)*values[:,0]*.2;jac[:,1,3]=(x+1)**2/np.exp(v)*values[:,1]*.4
        jac[:,3,0]=.02*x*x*.2
        for channel,k in enumerate((2,4,1)):jac[:,channel,k]=a[:,channel]*self.bound.spec.free[k].scale
        return values,jac

    def evaluate(self,z,level,gradient=True):
        self.calls.append((z.copy(),level,gradient));v,j=self._calculate(z)
        return v,j if gradient else None


def test_profile_reconstructs_full_model_and_derivatives_without_dividing_by_zero():
    e=SyntheticEvaluator();p=ProfiledEvaluator(e);z=np.array([.1,-1/.3,-1/.1,-.2,-1/.2])
    loss,g,values,jac=p.objective(z)
    direct,djac=e._calculate(p.last_z)
    np.testing.assert_allclose(values,direct,atol=2e-15)
    np.testing.assert_allclose(jac,djac,atol=2e-15)
    np.testing.assert_allclose(e.calls[0][0][p.scale_indices],0.)
    assert p.receipt['scale_linearity']['passed'] and p.receipt['full_parameter_count']==5
    assert p.receipt['input_key']!=p.receipt['unit_response_key']!=p.receipt['profiled_key']
    assert loss==pytest.approx(np.mean(((values.sum(axis=1)-e.data['xsec_nb_sr_GeV'])/p.error)**2))
    assert g.shape==(5,) and p.last_outer_jacobian.shape==(15,2)
    np.testing.assert_allclose(g[p.outer_indices],2*p.last_solution.residual@p.last_outer_jacobian/15,atol=1e-13)


def test_wrapper_profile_jacobian_matches_finite_differences_and_ignores_input_scales():
    p=ProfiledEvaluator(SyntheticEvaluator());z=np.array([.1,0.,0.,-.2,0.]);p.objective(z)
    expected=p.last_outer_jacobian.copy();fitted=p.last_z.copy();h=1e-5
    columns=[]
    for k in p.outer_indices:
        zp=z.copy();zm=z.copy();zp[k]+=h;zm[k]-=h
        p.objective(zp,False);plus=p.last_solution.residual.copy()
        p.objective(zm,False);minus=p.last_solution.residual.copy()
        columns.append((plus-minus)/(2*h))
    np.testing.assert_allclose(expected,np.stack(columns,axis=1),rtol=2e-7,atol=2e-9)
    alternate=z.copy();alternate[p.scale_indices]=10.;p.objective(alternate,False)
    np.testing.assert_allclose(p.last_z,fitted,atol=1e-14)
    assert p.last_outer_jacobian is None and p.receipt['scale_linearity'] is None


def test_reject_unhandled_scale_bounds_priors_and_wrong_linearity():
    e=SyntheticEvaluator();e.bound.spec.free[2].upper=2.
    with pytest.raises(ValueError,match='bounds'):ProfiledEvaluator(e)
    e=SyntheticEvaluator();e.bound.spec.free[2].prior_mean=1.;e.bound.spec.free[2].prior_sigma=.1
    with pytest.raises(ValueError,match='priors'):ProfiledEvaluator(e)
    e=SyntheticEvaluator();native=e.evaluate
    def wrong(*args,**kwargs):
        v,j=native(*args,**kwargs);j[:,3,2]=1.;return v,j
    e.evaluate=wrong;p=ProfiledEvaluator(e)
    with pytest.raises(ValueError,match='linearity'):p.objective(np.zeros(5))
    assert p.last_z is None


def test_full_gradient_survives_profile_rank_deficiency():
    e=SyntheticEvaluator();native=e.evaluate
    def duplicate(*args,**kwargs):
        v,j=native(*args,**kwargs);v[:,1]=v[:,0];j[:,1,:]=j[:,0,:]
        j[:,1,2]=0.;j[:,1,4]=v[:,0]*.2
        return v,j
    e.evaluate=duplicate;p=ProfiledEvaluator(e);loss,g,v,j=p.objective(np.zeros(5))
    assert p.last_solution.status=='rank_deficient' and p.last_outer_jacobian is None
    assert np.isfinite(g).all() and np.isfinite(j).all() and np.isfinite(loss)
