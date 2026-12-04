#!/usr/bin/env python3
"""Invoke with python -I WORKER FIXTURE OUTPUT; audit denies native/reference IO."""
import ctypes,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
fixture_path=Path(sys.argv[1]).resolve();output=Path(sys.argv[2]).resolve()
attempts=[];reads=[]
forbidden_roots=('/Users/pbarham/opt/genie-dev','/Users/pbarham/opt/genie-xsec-scan','/Users/pbarham/opt/ROOTEGPythia6','/opt/homebrew/Cellar/root/','/opt/homebrew/opt/root/',str(ROOT/'out/reference/'),str(ROOT/'out/reference-deps/'),str(ROOT/'out/external-sources/'))
def forbidden(name):
    return any(s in name for s in forbidden_roots) or 'libAPFEL' in name or 'libLHAPDF' in name

def audit(event,args):
    reject=event in ('subprocess.Popen','os.system')
    if event=='import':reject |= str(args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')
    if event in ('open','ctypes.dlopen') and isinstance(args[0],(str,bytes)):
        name=os.fsdecode(args[0]);reject |= forbidden(name)
        if event=='open':
            mode=args[1];reading=mode is None or (isinstance(mode,str) and not any(s in mode for s in ('w','a','x')))
            if reading:
                reads.append(name);reject |= '/audit/' in name and Path(name).resolve()!=fixture_path
    if reject:
        attempts.append(dict(event=event,target=str(args[0])));raise RuntimeError('Forbidden standalone operation: '+str(attempts[-1]))
sys.addaudithook(audit)
assert sys.flags.isolated and not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in os.environ)
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core import Target
from genie_diff_scanner.models import photon_coherent as density,photon_coherent_integrals as model
from genie_diff_scanner.models.high_energy_born import Constants as BornConstants
f=json.loads(fixture_path.read_text());c=density.Constants(BornConstants(*f['born_constants']),*f['other_constants']);v=jnp.asarray(f['vector']);scales=np.asarray(f['scales']);bounds=jnp.asarray(f['bounds']);expected=np.asarray(f['expected']);jac=np.asarray(f['jacobian']);order=tuple(f['orders']);target=Target(1000060120,12,6)
def fn(v):
    b=bounds if f['profile']=='full' else v[1:].reshape(3,2)
    return model.prediction({},1e5*jnp.exp(v[0]),target=target,probe_pdg=14,constants=c,bounds=b,orders=order,rule=f.get('rule','gauss'),panels=tuple(tuple(x) for x in f.get('panels',((0.,1.),(0.,1.)))),threshold_map=f.get('threshold_map',False)).values
print('PhotonCOH integral isolated eager/JIT/JVP/full VJP',flush=True)
eager=np.asarray(fn(v));compiled=np.asarray(jax.jit(fn)(v));den=max(float(np.max(abs(expected))),1e-300)
assert np.max(abs(eager-expected))/den<2e-10 and np.max(abs(compiled-expected))/den<2e-10
direction=jnp.linspace(-.07,.11,len(v))*scales;cotangent=jnp.asarray([.9]);_,tangent=jax.jit(lambda v,d:jax.jvp(fn,(v,),(d,)))(v,direction);adjoint=jax.jit(jax.grad(lambda v:jnp.vdot(fn(v),cotangent)))(v)
jvp_error=float(np.max(abs(tangent-jac@np.asarray(direction)))/den);vjp_error=float(np.max(abs(adjoint-jac.T@np.asarray(cotangent))*scales)/den)
assert jvp_error<2e-8 and vjp_error<2e-8
process=ctypes.CDLL(None);process._dyld_image_count.restype=ctypes.c_uint32;process._dyld_get_image_name.argtypes=[ctypes.c_uint32];process._dyld_get_image_name.restype=ctypes.c_char_p
images=[process._dyld_get_image_name(i).decode() for i in range(process._dyld_image_count())];assert not any(forbidden(p) or Path(p).name.startswith(('libGFw','libGPh')) for p in images)
modules=[n for n in sys.modules if n.split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')];assert not modules and not attempts
result=dict(passed=True,eager=eager.tolist(),compiled=compiled.tolist(),direction=np.asarray(direction).tolist(),cotangent=np.asarray(cotangent).tolist(),jvp=np.asarray(tangent).tolist(),vjp=np.asarray(adjoint).tolist(),saved_jacobian=jac.tolist(),jvp_scaled=jvp_error,vjp_scaled=vjp_error,loaded_images=images,native_modules=modules,forbidden_attempts=attempts,reference_reads=[p for p in reads if forbidden(p) or ('/audit/' in p and Path(p).resolve()!=fixture_path)],explicit_fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),production_source_hashes={str(Path(m.__file__).resolve()):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n,m in tuple(sys.modules.items()) if n.startswith('genie_diff_scanner') and getattr(m,'__file__','').endswith('.py')})
assert not result['reference_reads'];output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('Isolated operators passed',flush=True)
