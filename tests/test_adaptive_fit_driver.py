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
