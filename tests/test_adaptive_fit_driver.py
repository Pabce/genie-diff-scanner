"""Fit-driver integration: accepted/rejected state and fitted-scale resume."""
import importlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

@pytest.mark.parametrize('profile',[False,True])
def test_adaptive_driver_resumes_full_parameter_history(tmp_path,monkeypatch,profile):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    driver=importlib.import_module('run_all_xml_fit')
    x=np.linspace(-2,2,24)
    data=np.zeros(len(x),dtype=[('E_GeV',float),('omega_GeV',float),('theta_deg',float),('error_random_nb_sr_GeV',float),('xsec_nb_sr_GeV',float)])
    data['E_GeV']=2.;data['omega_GeV']=.5;data['theta_deg']=30.;data['error_random_nb_sr_GeV']=.1
    data['xsec_nb_sr_GeV']=1.2*np.exp(-(x-.1)**2)+.7*np.exp(-(x+1)**2)+.8*np.exp(-(x-1)**2)+.2+.02*x
    class Evaluator:
        def __init__(self,data,model,bound,out,*args,**kwargs):
            self.data,self.bound,self.out=data,bound,out;self.fit_level='coarse';self.points=np.zeros((len(data),3))
        def evaluate(self,z,level='coarse',gradient=True,indices=None):
            ids=[[c.name for c in self.bound.controls].index(n) for n in ('QEL-EM-XSecScale','MEC-EM-XSecScale','RES-EM-XSecScale')]
            physical=np.asarray(self.bound.physical(z));u=.04*z[0]
            basis=np.stack([np.exp(-(x-u)**2),np.exp(-(x+1)**2),np.exp(-(x-1)**2)],axis=1)
            values=np.c_[basis*physical[ids],.2+.02*x*z[2]];jac=np.zeros(values.shape+(len(z),))
            jac[:,0,0]=2*(x-u)*values[:,0]*.04;jac[:,3,2]=.02*x
            for channel,i in enumerate(ids):jac[:,channel,i]=basis[:,channel]*self.bound.spec.free[i].scale
            if indices is not None:values,jac=values[indices],jac[indices]
            return values,jac if gradient else None
        def objective(self,z,gradient=True):
            v,j=self.evaluate(z,gradient=gradient);r=(v.sum(axis=1)-self.data['xsec_nb_sr_GeV'])/.1
            return float(np.mean(r*r)),2*np.mean(r[:,None]*j.sum(axis=1)/.1,axis=0),v,j
    class Guard:
        def __init__(self,bound):self.bound=bound
        def project(self,z):
            z=np.array(z,copy=True)
            for i,c in enumerate(self.bound.spec.free):
                if c.lower is not None:z[i]=max(z[i],(c.lower-self.bound.centers[i])/c.scale)
            return z
        def check(self,z):return {'passed':True}
        def receipt(self):return {'synthetic':True}
        def active(self,z):return []
    monkeypatch.setattr(driver,'load_assets',lambda p:(data,None,dict(data={},assets={},indices=list(range(len(x))))))
    monkeypatch.setattr(driver,'Evaluator',Evaluator);monkeypatch.setattr(driver,'NativeKNOConstraints',Guard)
    monkeypatch.setattr(driver,'SmoothBranches',lambda *a:SimpleNamespace(select=lambda z:None,project=lambda z:z))
    def refinement(e,z,path,indices=None):
        result={'passed':True};driver.save(path,result);return result
    monkeypatch.setattr(driver,'refinement',refinement)
    monkeypatch.setattr(driver,'quality_report',lambda *a:{'global':{}})
    out=tmp_path/'fit'
    argv=['fit','--preparation',str(tmp_path),'--out',str(out),'--optimizer','adaptive-gauss-newton','--steps','3']
    if profile:argv+=['--profile-normalizations']
    monkeypatch.setattr(sys,'argv',argv);driver.main()
    history=json.loads((out/'history.json').read_text())
    assert len(history)==4 and len(history[-1]['z'])==36
    assert all(a['chi2_per_point']>b['chi2_per_point'] for a,b in zip(history,history[1:]))
    if profile:assert history[1]['kind']=='normalization_profile' and history[1]['profile']['outer_parameter_count']==33
    first=json.loads((out/'history.json').read_text())
    argv[argv.index('--steps')+1]='4';driver.main()
    resumed=json.loads((out/'history.json').read_text())
    assert resumed[:4]==first and resumed[-1]['step']==4
    assert resumed[-1]['trust_state']['accepted']>=history[-1]['trust_state']['accepted']
    # Changed numerical rules need a fresh, explicitly requalified stage.
    (out/'evaluations').mkdir();(out/'evaluations'/'old-cache').write_text('not reusable')
    refined=[]
    def check_seed(e,z,path,indices=None):
        refined.append(np.array(z));return refinement(e,z,path,indices)
    monkeypatch.setattr(driver,'refinement',check_seed)
    stage=tmp_path/'tighter'
    argv[argv.index('--out')+1]=str(stage);argv[argv.index('--steps')+1]='2'
    rules={'coarse':[[3,28,6,256],[3,4,6,256]],'fine':[[4,40,8,256],[4,8,8,256]]}
    rule_path=tmp_path/'rules.json';rule_path.write_text(json.dumps(rules))
    argv+=['--start-from',str(out),'--join-strides','2','1','--quadrature-rules',str(rule_path)]
    monkeypatch.setattr(sys,'argv',argv);driver.main()
    staged=json.loads((stage/'history.json').read_text())
    np.testing.assert_array_equal(refined[0],resumed[-1]['z'])
    assert staged[0]['z']==resumed[-1]['z']
    assert staged[0]['kind']=='numerical_restart' and staged[0]['source_step']==4
    assert staged[0]['trust_state']==resumed[-1]['trust_state']
    assert not (stage/'evaluations'/'old-cache').exists()
    assert json.loads((out/'history.json').read_text())==resumed
    identity=json.loads((stage/'identity.json').read_text())
    assert identity['rules']==rules
    assert identity['start_from']['entry']==resumed[-1]
    with pytest.raises(ValueError,match='restart dependency: data'):
        driver.restart_seed(out,{**identity,'data':{'different':True}})
    with pytest.raises(ValueError,match='Missing or ambiguous'):
        driver.restart_seed(out,identity,999)
    # An older checkpoint is an explicit choice, never silently the latest.
    assert driver.restart_seed(out,identity,2)['entry']==resumed[2]
    physical=tmp_path/'physical.json'
    payload={'parameters':{c['name']:v for c,v in zip(identity['spec']['free'],resumed[-1]['theta'])},
             'provenance':{'source_step':4,'reason':'Tighter native compatibility domain'}}
    physical.write_text(json.dumps(payload))
    seed=driver.parameter_seed(physical,identity)
    np.testing.assert_allclose(seed['entry']['z'],resumed[-1]['z'],atol=1e-12)
    assert seed['entry']['trust_state']==driver.trust_region.State().to_dict()
    assert seed['provenance']==payload['provenance']
    physical_stage=tmp_path/'physical-stage'
    physical_argv=['fit','--preparation',str(tmp_path),'--out',str(physical_stage),
                   '--optimizer','adaptive-gauss-newton','--steps','2','--start-parameters',str(physical)]
    if profile:physical_argv+=['--profile-normalizations']
    monkeypatch.setattr(sys,'argv',physical_argv);driver.main()
    ph=json.loads((physical_stage/'history.json').read_text())
    np.testing.assert_allclose(ph[0]['theta'],resumed[-1]['theta'],atol=1e-12)
    assert ph[0]['trust_state']==driver.trust_region.State().to_dict()
    assert not (physical_stage/'evaluations'/'old-cache').exists()
    payload['parameters'].pop(next(iter(payload['parameters'])));physical.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='every fitted control'):
        driver.parameter_seed(physical,identity)
    monkeypatch.setattr(sys,'argv',argv)
    rule_path.write_text(json.dumps({'coarse':[[2.5,2,4,256],[2,2,4,256]],'fine':rules['fine']}))
    with pytest.raises(ValueError,match='Quadrature rules require'):
        driver.main()
