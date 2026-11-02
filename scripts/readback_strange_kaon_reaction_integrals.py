"""Independent NumPy coordinate, native-request and saved-density readback."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
KEYS=('CKM-Vus','PionDecayConstant','SU3-D','SU3-F','AnomMagnMoment-P','AnomMagnMoment-N')
def rule(fixture,order):
    e=2.;ml=fixture['lepton_mass'];c=fixture['constants'];m=c[2] if fixture['reaction']=='PP' else c[1];mk=c[4] if fixture['reaction']=='NP' else c[3];r=m+mk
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
 p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--pure-only',action='store_true');a=p.parse_args();base=Path(a.base).resolve();pure=base/'pure-v2';native=base/'native-v1'
 fixture=json.loads((pure/'inputs.json').read_text());identity=json.loads((pure/'identity.json').read_text());assert all(sha(p)==h for p,h in identity['sources'].items());comp=json.loads((pure/'comparison.json').read_text());assert comp['passed']
 arrays=[];diagnostics=[]
 for order in comp['orders'][-2:]:
  path=pure/('rule-'+'-'.join(map(str,order))+'.npz');assert sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256'];d=np.load(path);points,weights=rule(fixture,order)
  roundoff=float(np.max(abs(points-d['points'])/(1+abs(points))));assert roundoff<1e-10
  np.testing.assert_allclose(weights,d['weights'],rtol=3e-10,atol=np.max(weights)*2e-13)
  assert np.all(weights>0) and np.all(d['statuses']<=1)
  value=float(weights@d['azimuth_values']);jac=weights@d['azimuth_jacobian'];np.testing.assert_allclose(value,d['value'],rtol=3e-13);np.testing.assert_allclose(jac,d['jacobian'],rtol=3e-12)
  arrays.append(dict(value=value,jac=jac,scales=d['scales'],vector=d['vector'],weights=weights,points=d['points']));diagnostics.append(dict(order=order,value=value,coordinate_roundoff=roundoff))
 low,high=arrays;ref=high['value'];scales=high['scales'];jac=high['jac'];weights=high['weights'];vr=abs(ref-low['value'])/abs(ref);gr=float(np.max(abs(jac-low['jac'])*scales/abs(ref)));assert vr<2e-7 and gr<3e-6
 if a.pure_only:
  result=dict(passed=True,reaction=fixture['reaction'],rules=diagnostics,value=ref,value_refinement=vr,scaled_jacobian_refinement=gr,source_identity=identity)
  out=base/'numpy-pure-readback-v1';out.mkdir(exist_ok=True);(out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_identity'},indent=2));return
 # Actual protocol request is regenerated from canonical saved pure points,
 # not the NumPy rule's slightly rounded independent coordinates.
 request=hashlib.sha256();reaction=dict(NN=1,NP=2,PP=3)[fixture['reaction']]
 for tl,tk,ct in high['points']:
  for phi in np.asarray([0.,2*np.pi/3,4*np.pi/3]):request.update(f'1000060120 14 {reaction} 2 {tl:.17g} {tk:.17g} {ct:.17g} {phi:.17g} 0\n'.encode())
 request_sha=request.hexdigest();ni=json.loads((native/'identity.json').read_text());assert all(sha(p)==h for p,h in ni['sources'].items());runtime=json.loads((native/'runtime/identity.json').read_text());assert all(sha(p)==h for p,h in runtime['files'].items());assert runtime['genie_commit']=='b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
 ns=runtime['configuration_namespace'];assert {str(p.resolve()):sha(p) for root in ns['roots'] for p in sorted(Path(root).glob('*.xml')) if p.is_file()}==ns['files'];assert all(sha(p)==h for p,h in json.loads((native/'loaded-images.json').read_text()).items())
 values={};files={};params={}
 for meta in sorted(native.glob('*.json')):
  r=json.loads(meta.read_text())
  if not {'parameters','request_sha256','header','native_rows'}<=set(r):continue
  archive=meta.with_suffix('.npz');assert sha(archive)==r['sha256'] and r['request_sha256']==request_sha
  d=np.load(archive)['density'];assert d.shape==(len(weights),3) and np.isfinite(d).all();assert r['header']['constants']==fixture['constants']
  assert all(float(r['header']['registry'][k]['value'])==r['parameters'][k] for k in KEYS)
  values[meta.stem]=float(weights@((2*np.pi/3)*np.sum(d,axis=1)));params[meta.stem]=r['parameters'];files[str(meta)]=sha(meta);files[str(archive)]=sha(archive)
 assert len(values)==49;ve=abs(values['nominal']-ref)/abs(ref);assert ve<2e-7;checks=[]
 for i,key in enumerate(KEYS):
  for fraction in (1e-3,2.5e-4):
   step=scales[i]*fraction
   for m in (-2,-1,1,2):
    expected=dict(fixture['parameters']);expected[key]=float(high['vector'][i]+m*step);assert params[f'xml-{i}-h{fraction:g}-m{m:+d}']==expected
   vs=[values[f'xml-{i}-h{fraction:g}-m{m:+d}'] for m in (-2,-1,1,2)];fd=(vs[0]-8*vs[1]+8*vs[2]-vs[3])/(12*step);error=float(abs(fd-jac[i])*scales[i]/abs(ref));assert error<3e-6;checks.append(dict(key=key,step=float(step),derivative=float(fd),scaled_error=error))
 iso=json.loads((base/'isolated-v1/result.json').read_text());resume=json.loads((base/'isolated-v1/resume-result.json').read_text());assert iso['passed'] and resume['passed'] and resume['model_operator_evaluations']==0
 iso_identity=iso['identity'];assert iso_identity==resume['identity'] and sha(base/'isolated-v1/inputs.json')==iso_identity['input_sha256']
 assert all(sha(p)==h for p,h in iso_identity['physics_sources'].items())
 worker=Path(__file__).resolve().parent/'strange_kaon_reaction_integrals_isolated_worker.py';assert sha(worker)==iso_identity['worker_sha256']
 stages={}
 for name,r in iso['stage_artifacts'].items():
  assert sha(r['path'])==r['sha256'] and resume['stage_artifacts'][name]==r
  receipt=json.loads((base/'isolated-v1'/('stage-'+name+'.json')).read_text());assert receipt['identity']==iso_identity and receipt['artifact']==r['path'] and receipt['sha256']==r['sha256'];stages[name]=np.load(r['path'])
 for name in ('ordinary-direct','jit'):
  assert np.max(abs(stages[name]['value']-ref))/abs(ref)<2e-10;np.testing.assert_array_equal(stages[name]['status'],[0]);np.testing.assert_array_equal(stages[name]['gradient'],[7])
 assert np.max(abs(stages['full-jacobian']['jacobian'][0]-jac)*scales/abs(ref))<2e-8
 direction=stages['jvp']['direction'];cotangent=stages['full-vjp']['cotangent']
 assert np.max(abs(stages['jvp']['jvp']-jac@direction))/abs(ref)<2e-8
 assert np.max(abs(stages['full-vjp']['vjp']-jac*cotangent[0])*scales/abs(ref))<2e-8
 for name in ('ordinary-direct','jit','full-jacobian','jvp'):
  stage_report=json.loads((base/'isolated-v1'/(name+'-result.json')).read_text());assert stage_report['passed'] and stage_report['python_isolated'] and stage_report['identity']==iso_identity
  assert stage_report['fresh_home']==str(base/'isolated-v1/home') and stage_report['fresh_cwd']==str(base/'isolated-v1/cwd')
  assert stage_report['stage_artifacts'][name]==iso['stage_artifacts'][name]
  for key in ('forbidden_attempts','forbidden_reads','native_images','native_modules'):assert not stage_report[key]
 for name in ('ordinary-direct','jit','full-jacobian','jvp','full-vjp','resume'):
  run=json.loads((base/'isolated-v1'/(name+'-run.json')).read_text());assert run['command'][1]=='-I' and run['command'][2]==str(worker)
  assert run['environment']['HOME']==str(base/'isolated-v1/home') and not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in run['environment'])
 for key in ('forbidden_attempts','forbidden_reads','native_images','native_modules'):assert not iso[key] and not resume[key]
 result=dict(passed=True,reaction=fixture['reaction'],rules=diagnostics,value=values['nominal'],jacobian=jac.tolist(),value_refinement=vr,scaled_jacobian_refinement=gr,native_value_relative=ve,native_vectors=49,native_rows=49*len(weights)*3,request_sha256=request_sha,checks=checks,max_scaled_six_FD=max(x['scaled_error'] for x in checks),files=files,source_identity=identity,isolated_errors=iso['errors'],resume_evaluations=0,full_tune_qualified=False)
 out=base/'numpy-readback-v1';out.mkdir(exist_ok=True);tmp=out/'result.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(out/'result.json');print(json.dumps({k:v for k,v in result.items() if k not in ('files','checks','source_identity')},indent=2))
if __name__=='__main__':main()
