"""Guarded ordinary direct value plus real source/input-bound stage reuse.

Completed v1 JIT operators are imported by exact artifact/fixture/core-source
identity and never recomputed. Ordinary direct means no outer jax.jit wrapper;
the model's lax.map and other JAX primitives may compile internally.
"""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import sys

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic_json(path,value):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


class BoundStages:
    """Checkpoint references are reusable only at identical source/input identity."""
    def __init__(self,directory,identity):
        self.directory=Path(directory)
        self.identity=identity

    def receipt(self,name):return self.directory/('stage-'+name+'.json')

    def load(self,name):
        path=self.receipt(name)
        if not path.exists():return None
        r=json.loads(path.read_text())
        if r['identity']!=self.identity:
            raise ValueError('Checkpoint source/input identity changed')
        artifact=Path(r['artifact'])
        if sha(artifact)!=r['sha256']:
            raise ValueError('Checkpoint artifact content changed')
        return artifact

    def record(self,name,artifact):
        path=self.receipt(name)
        if path.exists():
            if self.load(name)!=Path(artifact):raise ValueError('Checkpoint artifact path changed')
            return
        atomic_json(path,dict(identity=self.identity,artifact=str(Path(artifact)),sha256=sha(artifact)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('--checkpoint-only',action='store_true')
    parser.add_argument('--resume-only',action='store_true')
    args=parser.parse_args()
    here=Path(args.directory).resolve();root=Path(__file__).resolve().parents[1]
    bridge=json.loads((here/'bridge.json').read_text())
    # These two explicit completed inputs are permitted alongside the new
    # worker's output directory. No general access to other audits is allowed.
    explicit_reads={bridge['operator_artifact'],bridge['operator_result'],bridge['operator_inputs']}
    forbidden_roots=('/Users/pbarham/opt/genie-dev','/Users/pbarham/opt/genie-xsec-scan',
        '/Users/pbarham/opt/ROOTEGPythia6','/opt/homebrew/Cellar/root/','/opt/homebrew/opt/root/',
        str(root/'out/reference/'),str(root/'out/reference-deps/'),str(root/'out/external-sources/'))
    attempts=[];reads=set()
    def forbidden(value):
        if not isinstance(value,(str,bytes)):return False
        name=os.fsdecode(value)
        return (any(s in name for s in forbidden_roots)
            or ('/audit/' in name and str(here) not in name and name not in explicit_reads)
            or 'libLHAPDF' in name or 'libAPFEL' in name)
    def audit(event,event_args):
        reject=event in ('subprocess.Popen','os.system')
        if event=='import':reject|=str(event_args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')
        if event in ('open','ctypes.dlopen'):reject|=forbidden(event_args[0])
        if event=='open' and isinstance(event_args[0],str):reads.add(event_args[0])
        if reject:
            attempts.append(dict(event=event,target=str(event_args[0])));raise RuntimeError(str(attempts[-1]))
    sys.addaudithook(audit)
    assert sys.flags.isolated and Path.cwd()==here/'cwd' and Path.home()==here/'home'
    assert not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in os.environ)
    assert sha(bridge['operator_artifact'])==bridge['operator_sha256']
    assert sha(bridge['operator_result'])==bridge['operator_result_sha256']
    assert sha(bridge['operator_inputs'])==bridge['input_sha256']==sha(here/'inputs.json')
    assert sha(__file__)==bridge['worker_sha256']
    assert all(sha(p)==h for p,h in bridge['physics_sources'].items())
    old=json.loads(Path(bridge['operator_result']).read_text())
    assert old['passed'] and old['operators_sha256']==bridge['operator_sha256'] and old['input_sha256']==bridge['input_sha256']
    identity=dict(worker_sha256=sha(__file__),input_sha256=bridge['input_sha256'],physics_sources=bridge['physics_sources'],bridge_sha256=sha(here/'bridge.json'))
    stages=BoundStages(here,identity)
    artifact=stages.load('completed-operators')
    imported=False
    if artifact is None:
        if args.resume_only:raise RuntimeError('Missing completed operator checkpoint on resume-only path')
        stages.record('completed-operators',Path(bridge['operator_artifact']))
        artifact=stages.load('completed-operators');imported=True
    import numpy as np
    fixture=json.loads((here/'inputs.json').read_text());op=np.load(artifact)
    expected=fixture['value'];jac=np.asarray(fixture['jacobian']);scales=np.asarray(fixture['scales'])
    np.testing.assert_allclose(op['value'],expected,rtol=2e-10)
    assert float(np.max(abs(op['jacobian'][0]-jac)*scales/abs(expected)))<2e-8
    np.testing.assert_allclose(op['jvp'],op['jacobian']@op['direction'],rtol=2e-10,atol=abs(expected)*2e-12)
    assert float(np.max(abs(op['vjp']-op['jacobian'].T@op['cotangent'])*scales/abs(expected)))<2e-10
    if args.checkpoint_only:
        atomic_json(here/'checkpoint-import.json',dict(passed=True,operator_evaluations=0,stage_identity=identity,operator_artifact_sha256=sha(artifact),imported=imported))
        print('Source/input-bound completed operator checkpoint imported; zero operator evaluations',flush=True)
        return
    direct=stages.load('ordinary-direct')
    direct_evaluations=0
    if direct is None:
        if args.resume_only:raise RuntimeError('Missing direct-value checkpoint on resume-only path')
        import jax
        jax.config.update('jax_enable_x64',True)
        import jax.numpy as jnp
        from genie_diff_scanner.models import strange_kaon as density,strange_kaon_integrals as model
        from genie_diff_scanner.core import Target,Status
        vector=jnp.asarray(fixture['vector']);order=fixture['order'];c=density.Constants(*fixture['constants'])
        print('Guarded ordinary direct model.prediction: no outer jax.jit; lax.map may compile internally',flush=True)
        # Deliberately call the ordinary model API with no outer jit wrapper.
        prediction=model.prediction(dict(zip(density.KEYS,vector)),2.,reaction='NN',
            target=Target(1000060120,12,6),probe_pdg=14,hit_mass=fixture['hit_mass'],
            lepton_mass=fixture['lepton_mass'],constants=c,momentum_order=order[0],
            angular_order=order[1],kaon_order=order[2])
        value=np.asarray(prediction.values);statuses=np.asarray(prediction.value_status);gradient=np.asarray(prediction.gradient_status)
        assert int(statuses[0])==Status.OK and int(gradient[0])==Status.UNQUALIFIED
        assert float(np.max(abs(value-expected))/abs(expected))<2e-10
        direct=here/'ordinary-direct.npz';tmp=here/'ordinary-direct.tmp.npz'
        np.savez_compressed(tmp,value=value,value_status=statuses,gradient_status=gradient);tmp.replace(direct)
        stages.record('ordinary-direct',direct);direct_evaluations=1
    direct_data=np.load(direct);direct_error=float(np.max(abs(direct_data['value']-expected))/abs(expected))
    assert direct_error<2e-10 and np.array_equal(direct_data['value_status'],[0]) and np.array_equal(direct_data['gradient_status'],[7])
    # The resumed proof imports no JAX production code and runs no model path.
    # Both cached stages are still re-read and their full identities rechecked.
    process=ctypes.CDLL(None);process._dyld_image_count.restype=ctypes.c_uint32;process._dyld_get_image_name.argtypes=[ctypes.c_uint32];process._dyld_get_image_name.restype=ctypes.c_char_p
    images=[process._dyld_get_image_name(i).decode() for i in range(process._dyld_image_count())]
    native_images=[p for p in images if forbidden(p) or Path(p).name.startswith(('libGFw','libGPh'))]
    native_modules=[p for p in sys.modules if p.split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')]
    assert not attempts and not native_images and not native_modules
    report=dict(passed=True,ordinary_direct_value_error=direct_error,
        execution_label='ordinary direct model.prediction without outer jax.jit; internal lax.map may compile',
        ordinary_direct_evaluations=direct_evaluations,operator_evaluations=0,
        reused_completed_operator_stage=True,reused_direct_stage=direct_evaluations==0,
        operator_artifact_sha256=sha(artifact),ordinary_direct_sha256=sha(direct),
        stage_identity=identity,python_isolated=True,fresh_home=str(Path.home()),fresh_cwd=str(Path.cwd()),
        forbidden_attempts=attempts,forbidden_reads=sorted(p for p in reads if forbidden(p)),
        native_images=native_images,native_modules=native_modules,loaded_images=images,environment=dict(os.environ))
    target=here/('resume-result.json' if args.resume_only else 'direct-result.json')
    atomic_json(target,report)
    print('Guarded direct/resume proof passed; direct evaluations',direct_evaluations,'operator evaluations 0',flush=True)


if __name__=='__main__':main()
