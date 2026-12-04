"""Guarded isolated operators with source/input/artifact-bound per-stage resume."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import sys

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,value):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

class BoundStages:
    def __init__(self,directory,identity):self.directory,self.identity=Path(directory),identity
    def load(self,name):
        path=self.directory/('stage-'+name+'.json')
        if not path.exists():return None
        r=json.loads(path.read_text())
        if r['identity']!=self.identity:raise ValueError('Checkpoint source/input identity changed')
        artifact=Path(r['artifact'])
        if sha(artifact)!=r['sha256']:raise ValueError('Checkpoint artifact content changed')
        return artifact
    def record(self,name,artifact):
        path=self.directory/('stage-'+name+'.json')
        if path.exists():
            if self.load(name)!=artifact:raise ValueError('Checkpoint artifact path changed')
            return
        save(path,dict(identity=self.identity,artifact=str(artifact),sha256=sha(artifact)))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory');parser.add_argument('--resume-only',action='store_true');parser.add_argument('--stage',choices=('ordinary-direct','jit','full-jacobian','jvp','full-vjp'));a=parser.parse_args()
    here=Path(a.directory).resolve();root=Path(__file__).resolve().parents[1]
    forbidden_roots=('/Users/pbarham/opt/genie-dev','/Users/pbarham/opt/genie-xsec-scan','/Users/pbarham/opt/ROOTEGPythia6','/opt/homebrew/Cellar/root/','/opt/homebrew/opt/root/',str(root/'out/reference/'),str(root/'out/reference-deps/'),str(root/'out/external-sources/'))
    attempts=[];reads=set()
    def forbidden(value):
        if not isinstance(value,(str,bytes)):return False
        name=os.fsdecode(value)
        return any(s in name for s in forbidden_roots) or ('/audit/' in name and str(here) not in name) or 'libLHAPDF' in name or 'libAPFEL' in name
    def audit(event,args):
        reject=event in ('subprocess.Popen','os.system')
        if event=='import':reject|=str(args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')
        if event in ('open','ctypes.dlopen'):reject|=forbidden(args[0])
        if event=='open' and isinstance(args[0],str):reads.add(args[0])
        if reject:attempts.append(dict(event=event,target=str(args[0])));raise RuntimeError(str(attempts[-1]))
    sys.addaudithook(audit)
    assert sys.flags.isolated and Path.cwd()==here/'cwd' and Path.home()==here/'home'
    assert not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in os.environ)
    identity=json.loads((here/'identity.json').read_text())
    assert sha(__file__)==identity['worker_sha256'] and sha(here/'inputs.json')==identity['input_sha256']
    assert all(sha(p)==h for p,h in identity['physics_sources'].items())
    import numpy as np
    fixture=json.loads((here/'inputs.json').read_text());expected=fixture['value'];expected_jac=np.asarray(fixture['jacobian']);scales=np.asarray(fixture['scales'])
    direction=np.linspace(-.07,.11,6)*scales;cotangent=np.asarray([.9]);stages=BoundStages(here,identity);artifacts={};evaluations=0
    names=('ordinary-direct','jit','full-jacobian','jvp','full-vjp')
    # Inspect all existing stages before importing JAX, so resume-only runs do
    # no production model/operator evaluation while checking complete inputs.
    for name in names:
        artifact=stages.load(name)
        if artifact is not None:artifacts[name]=artifact
        elif a.resume_only:raise RuntimeError('Missing stage on resume-only path: '+name)
    if len(artifacts)<len(names):
        import jax
        jax.config.update('jax_enable_x64',True)
        import jax.numpy as jnp
        from genie_diff_scanner.models import strange_kaon as density,strange_kaon_reaction_integrals as model
        from genie_diff_scanner.core import Target,Status
        loaded_sources={str(Path(module.__file__).resolve()):sha(module.__file__) for name,module in tuple(sys.modules.items()) if name.startswith('genie_diff_scanner') and getattr(module,'__file__',None) and str(module.__file__).endswith('.py')}
        assert all(identity['physics_sources'].get(p)==h for p,h in loaded_sources.items()),'Unbound production source import'
        vector=jnp.asarray(fixture['vector']);order=fixture['order'];c=density.Constants(*fixture['constants'])
        opts=dict(reaction=fixture['reaction'],target=Target(1000060120,12,6),probe_pdg=14,hit_mass=fixture['hit_mass'],lepton_mass=fixture['lepton_mass'],constants=c,momentum_order=order[0],angular_order=order[1],kaon_order=order[2])
        fn=lambda v:model.prediction(dict(zip(density.KEYS,v)),2.,**opts).values
        for name in names:
            if name in artifacts or (a.stage is not None and name!=a.stage):continue
            print('Guarded',fixture['reaction'],name,'full support',order,flush=True)
            if name in ('ordinary-direct','jit'):
                run=lambda v:model.prediction(dict(zip(density.KEYS,v)),2.,**opts)
                prediction=run(vector) if name=='ordinary-direct' else jax.jit(run)(vector)
                data=dict(value=np.asarray(prediction.values),status=np.asarray(prediction.value_status),gradient=np.asarray(prediction.gradient_status))
                assert int(data['status'][0])==Status.OK and int(data['gradient'][0])==Status.UNQUALIFIED
                assert np.max(abs(data['value']-expected))/abs(expected)<2e-10
            elif name=='full-jacobian':
                data=dict(jacobian=np.asarray(jax.jit(jax.jacfwd(fn))(vector)))
                assert np.max(abs(data['jacobian'][0]-expected_jac)*scales/abs(expected))<2e-8
            elif name=='jvp':
                _,tangent=jax.jit(lambda v,d:jax.jvp(fn,(v,),(d,)))(vector,jnp.asarray(direction))
                data=dict(jvp=np.asarray(tangent),direction=direction)
                assert np.max(abs(data['jvp']-expected_jac@direction))/abs(expected)<2e-8
            else:
                adjoint=jax.jit(lambda v:jax.vjp(fn,v)[1](jnp.asarray(cotangent))[0])(vector)
                data=dict(vjp=np.asarray(adjoint),cotangent=cotangent)
                assert data['vjp'].shape==(6,) and np.max(abs(data['vjp']-.9*expected_jac)*scales/abs(expected))<2e-8
            artifact=here/(name+'.npz');tmp=here/(name+'.tmp.npz');np.savez_compressed(tmp,**data);tmp.replace(artifact);stages.record(name,artifact);artifacts[name]=stages.load(name);evaluations+=1
            print('Atomic source-bound stage complete',name,flush=True)
    process=ctypes.CDLL(None);process._dyld_image_count.restype=ctypes.c_uint32;process._dyld_get_image_name.argtypes=[ctypes.c_uint32];process._dyld_get_image_name.restype=ctypes.c_char_p
    images=[process._dyld_get_image_name(i).decode() for i in range(process._dyld_image_count())]
    native_images=[p for p in images if forbidden(p) or Path(p).name.startswith(('libGFw','libGPh'))];native_modules=[p for p in sys.modules if p.split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')]
    assert not attempts and not native_images and not native_modules
    if a.stage is not None and len(artifacts)<len(names):
        save(here/(a.stage+'-result.json'),dict(passed=True,model_operator_evaluations=evaluations,stage_artifacts={k:dict(path=str(v),sha256=sha(v)) for k,v in artifacts.items()},identity=identity,python_isolated=True,fresh_home=str(Path.home()),fresh_cwd=str(Path.cwd()),forbidden_attempts=attempts,forbidden_reads=sorted(p for p in reads if forbidden(p)),native_images=native_images,native_modules=native_modules,loaded_images=images,environment=dict(os.environ)))
        return
    data={k:np.load(v) for k,v in artifacts.items()}
    for name in ('ordinary-direct','jit'):
        assert np.max(abs(data[name]['value']-expected))/abs(expected)<2e-10
        np.testing.assert_array_equal(data[name]['status'],[0]);np.testing.assert_array_equal(data[name]['gradient'],[7])
    jac=data['full-jacobian']['jacobian'];tangent=data['jvp']['jvp'];adjoint=data['full-vjp']['vjp']
    errors=dict(direct=float(np.max(abs(data['ordinary-direct']['value']-expected))/abs(expected)),jit=float(np.max(abs(data['jit']['value']-expected))/abs(expected)),jacobian=float(np.max(abs(jac[0]-expected_jac)*scales/abs(expected))),jvp=float(np.max(abs(tangent-jac@direction))/abs(expected)),vjp=float(np.max(abs(adjoint-jac.T@cotangent)*scales/abs(expected))))
    assert max(errors.values())<2e-8
    lhs=float(tangent@cotangent);rhs=float(direction@adjoint);dot_error=abs(lhs-rhs)/np.sum(abs(direction*.9*expected_jac));assert dot_error<2e-10
    save(here/('resume-result.json' if a.resume_only else 'result.json'),dict(passed=True,errors=errors,dot_error=dot_error,model_operator_evaluations=evaluations,resume_only=a.resume_only,stage_artifacts={k:dict(path=str(v),sha256=sha(v)) for k,v in artifacts.items()},identity=identity,python_isolated=True,fresh_home=str(Path.home()),fresh_cwd=str(Path.cwd()),forbidden_attempts=attempts,forbidden_reads=sorted(p for p in reads if forbidden(p)),native_images=native_images,native_modules=native_modules,loaded_images=images,environment=dict(os.environ),scope='Bounded XML operators; raw generic gradients remain UNQUALIFIED'))
    print('Guarded complete; actual model/operator evaluations',evaluations,flush=True)
if __name__=='__main__':main()
