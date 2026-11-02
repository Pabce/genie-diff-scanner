"""Independent NumPy readback of full-support NN saved science, without JAX.

Rebuilds the complete live rule and contractions from coordinates, observations
and node Jacobians. Receipts alone never establish scalar or FD correctness.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
KEYS=('CKM-Vus','PionDecayConstant','SU3-D','SU3-F','AnomMagnMoment-P','AnomMagnMoment-N')


def rule(fixture,order):
    e=2.;ml=fixture['lepton_mass'];c=fixture['constants'];m=c[1];mk=c[3];r=m+mk
    s=m*m+2*m*e;lam=np.sqrt((s-(r+ml)**2)*(s-(r-ml)**2));a=e*(s+ml*ml-r*r);b=(e+m)*lam
    lower=max(0.,(a-b)/(2*s));back=max(0.,(b-a)/(2*s));upper=(a+b)/(2*s)
    zps=[];wps=[]
    for n in order:
        z,w=np.polynomial.legendre.leggauss(n);zps.append((z+1)/2);wps.append(w/2)
    zp,zc,zk=zps;wp,wc,wk=wps;points=[];weights=[]
    for lo,hi,capped in ((lower,back,False),(max(lower,back),upper,True)):
        p=lo+(hi-lo)*np.sin(np.pi*zp/2)**2
        el=np.sqrt(p*p+ml*ml);tl=p*p/(el+ml);pw=(hi-lo)*(np.pi/2)*np.sin(np.pi*zp)*wp*p/el
        if capped:
            cl=(r*r-m*m-ml*ml-2*m*e+2*(e+m)*el)/(2*e*p)
            ct=cl[:,None]+(1-cl[:,None])*zc[None,:]**2
            cw=(1-cl[:,None])*2*zc[None,:]*wc[None,:]
        else:
            ct=np.broadcast_to(-1+2*zc[None,:],(order[0],order[1]));cw=np.broadcast_to(2*wc[None,:],ct.shape)
        tls=np.broadcast_to(tl[:,None],ct.shape).ravel();cts=ct.ravel();ps=np.broadcast_to(p[:,None],ct.shape).ravel()
        q2=ps*ps+e*e-2*e*ps*cts;h=e-(tls+ml)+m;w2=h*h-q2
        center=h*(w2+mk*mk-m*m)/(2*w2);half=np.sqrt(q2)*np.sqrt((w2-(m+mk)**2)*(w2-(m-mk)**2))/(2*w2)
        tklo=np.maximum(0.,center-half-mk);tkhi=np.minimum(center+half-mk,e-mk-ml-tls)
        tk=tklo[:,None]+(tkhi-tklo)[:,None]*zk[None,:]
        tw=(tkhi-tklo)[:,None]*wk[None,:]
        points.append(np.stack((np.broadcast_to(tls[:,None],tk.shape),tk,np.broadcast_to(cts[:,None],tk.shape)),axis=-1).reshape(-1,3))
        weights.append(((pw[:,None]*cw).ravel()[:,None]*tw).ravel())
    return np.concatenate(points),np.concatenate(weights)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True);args=parser.parse_args();base=Path(args.base).resolve();pure=base/'pure-pilot-v2';native=base/'native-v1'
    fixture=json.loads((pure/'inputs.json').read_text());identity=json.loads((pure/'identity.json').read_text());assert all(sha(p)==h for p,h in identity['sources'].items())
    compare=json.loads((pure/'comparison.json').read_text());assert compare['passed'];coarse,fine=map(tuple,compare['orders'][-2:]);assert all(2*x==y for x,y in zip(coarse,fine))
    arrays=[];rules=[];files={str(Path(__file__)):sha(__file__)}
    for order in (coarse,fine):
        path=pure/('rule-'+'-'.join(map(str,order))+'.npz');meta=path.with_suffix('.json');assert json.loads(meta.read_text())['sha256']==sha(path)
        d=np.load(path);points,weights=rule(fixture,order)
        # The smallest cap corners amplify ordinary float64 differences in
        # W²-R² through sqrt(lambda); compare GeV coordinates at an absolute
        # arithmetic scale, and independently require their integrated weights
        # and contractions to agree much more tightly than the science gates.
        coordinate_roundoff=float(np.max(abs(points-d['points'])/(1+abs(points))))
        assert coordinate_roundoff<1e-10
        np.testing.assert_allclose(weights,d['weights'],rtol=3e-10,atol=np.max(weights)*2e-13)
        assert np.all(weights>0) and np.all(d['statuses']<=1) and np.isfinite(d['azimuth_values']).all() and np.isfinite(d['azimuth_jacobian']).all()
        value=float(weights@d['azimuth_values']);jac=weights@d['azimuth_jacobian'];np.testing.assert_allclose(value,d['value'],rtol=3e-13);np.testing.assert_allclose(jac,d['jacobian'],rtol=3e-12)
        arrays.append(dict(value=value,jac=jac,scales=d['scales'],vector=d['vector'],weights=weights,points=points));rules.append(dict(order=order,value=value,max_scaled_coordinate_roundoff=coordinate_roundoff))
        files.update({str(path):sha(path),str(meta):sha(meta)})
    low,high=arrays;ref=high['value'];scales=high['scales'];jac=high['jac'];weights=high['weights'];vref=abs(high['value']-low['value'])/abs(ref);gref=float(np.max(abs(high['jac']-low['jac'])*scales/abs(ref)));assert vref<2e-7 and gref<3e-6
    native_summary=json.loads((native/'summary.json').read_text());assert native_summary['passed']
    native_identity=json.loads((native/'identity.json').read_text())
    bridge=json.loads((native/'driver-source-bridge.json').read_text())
    assert bridge['passed'] and bridge['complete_science_immutable']
    assert sha(bridge['historical_driver'])==bridge['historical_sha256']
    assert sha(bridge['current_driver'])==bridge['current_sha256']
    for p,h in native_identity['sources'].items():
        if sha(p)!=h:
            assert p==bridge['current_driver'] and h==bridge['historical_sha256']
    runtime=json.loads((native/'runtime/identity.json').read_text())
    assert runtime['genie_commit']=='b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
    assert all(sha(p)==h for p,h in runtime['files'].items())
    namespace=runtime['configuration_namespace']
    actual={str(p.resolve()):sha(p) for root in namespace['roots'] for p in sorted(Path(root).glob('*.xml')) if p.is_file()}
    assert actual==namespace['files']
    values={};readbacks=[];parameters_by_name={}
    for meta in sorted(native.glob('*.json')):
        r=json.loads(meta.read_text())
        if not {'parameters','request_sha256','header','native_rows'}<=set(r):continue
        archive=meta.with_suffix('.npz');assert sha(archive)==r['sha256'];d=np.load(archive)['density'];assert d.shape==(len(weights),3) and np.isfinite(d).all()
        nominal=fixture['parameters']
        assert all(float(r['header']['registry'][k]['value'])==r['parameters'][k] for k in KEYS)
        value=float(weights@((2*np.pi/3)*np.sum(d,axis=1)));values[meta.stem]=value;parameters_by_name[meta.stem]=r['parameters'];readbacks.append(dict(vector=meta.stem,consumer_parameters=r['parameters']))
        files.update({str(meta):sha(meta),str(archive):sha(archive)})
    assert len(values)==49
    value_error=abs(values['nominal']-ref)/abs(ref);assert value_error<2e-7
    checks=[]
    for i,key in enumerate(KEYS):
        for fraction in (1e-3,2.5e-4):
            step=scales[i]*fraction
            for multiplier in (-2,-1,1,2):
                expected=dict(fixture['parameters']);expected[key]=float(high['vector'][i]+multiplier*step)
                assert parameters_by_name[f'xml-{i}-h{fraction:g}-m{multiplier:+d}']==expected
            fv=[values[f'xml-{i}-h{fraction:g}-m{m:+d}'] for m in (-2,-1,1,2)];fd=(fv[0]-8*fv[1]+8*fv[2]-fv[3])/(12*step);error=float(abs(fd-jac[i])*scales[i]/abs(ref));assert error<3e-6
            checks.append(dict(key=key,step=float(step),derivative=float(fd),scaled_error=error))
    for p in (pure/'comparison.json',pure/'identity.json',pure/'inputs.json',native/'identity.json',native/'summary.json',native/'runtime/identity.json',native/'loaded-images.json',native/'driver-source-v1.py',native/'driver-source-bridge.json',base/'geometry-v2/result.json',base/'isolated-v1/result.json',base/'resume-guard-v1/result.json'):
        files[str(p)]=sha(p)
    images=json.loads((native/'loaded-images.json').read_text());assert all(sha(p)==h for p,h in images.items())
    iso=json.loads((base/'isolated-v1/result.json').read_text());assert iso['passed'] and not iso['forbidden_reads'] and not iso['native_images'] and not iso['forbidden_attempts']
    guard=json.loads((base/'resume-guard-v1/result.json').read_text());assert guard['passed'] and guard['tests']==2 and all(sha(p)==h for p,h in guard['sources'].items())
    result=dict(passed=True,scope='One full-support NN C12 +14 E2 contribution; no p+n or NN+NP+PP total; no stochastic Integral equivalence',rules=rules,value_refinement=float(vref),scaled_six_jacobian_refinement=gref,native_value_error=value_error,native_vectors=49,native_density_rows=49*len(weights)*3,FD_checks=checks,max_scaled_six_FD=max(x['scaled_error'] for x in checks),consumer_readbacks=readbacks,files=files)
    target=base/'numpy-readback-v1';target.mkdir(exist_ok=True);tmp=target/'result.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(target/'result.json');print(json.dumps({k:v for k,v in result.items() if k not in ('files','consumer_readbacks','FD_checks')},indent=2))


if __name__=='__main__':main()
