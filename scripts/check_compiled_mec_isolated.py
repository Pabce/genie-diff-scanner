#!/usr/bin/env python3
"""Fresh -I operator worker: fixture/output arguments, one declared tensor only."""
import ctypes,gzip,hashlib,json,os,sys
from pathlib import Path
fixture_path=Path(sys.argv[1]).resolve();output=Path(sys.argv[2]).resolve()
f=json.loads(fixture_path.read_text());asset_path=Path(f['spec']['assets'][0]['path']).resolve()
ROOT=Path(__file__).resolve().parents[1]
attempts=[];reads=[]
forbidden_roots=('/Users/pbarham/opt/genie-dev','/Users/pbarham/opt/genie-xsec-scan','/Users/pbarham/opt/ROOTEGPythia6','/opt/homebrew/Cellar/root/','/opt/homebrew/opt/root/',str(ROOT/'out/reference'),str(ROOT/'out/external-sources'))
def forbidden(name):return any(p in name for p in forbidden_roots) or any(x in name for x in ('libAPFEL','libLHAPDF'))
def audit(event,args):
    reject=event in ('subprocess.Popen','os.system','os.posix_spawn','os.fork')
    if event=='import':reject |= str(args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')
    if event in ('open','ctypes.dlopen') and isinstance(args[0],(str,bytes)):
        name=os.fsdecode(args[0]);resolved=Path(name).resolve()
        reading=event=='open' and (args[1] is None or (isinstance(args[1],str) and not any(x in args[1] for x in ('w','a','x'))))
        if reading:reads.append(str(resolved))
        reject |= forbidden(str(resolved)) and not (reading and resolved==asset_path)
        if reading:reject |= '/audit/' in str(resolved) and resolved!=fixture_path
    if reject:
        attempts.append(dict(event=event,target=str(args[0])));raise RuntimeError('Forbidden standalone operation: '+str(attempts[-1]))
sys.addaudithook(audit)
assert sys.flags.isolated and Path.cwd().resolve()==Path(os.environ['HOME']).resolve()
assert not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in os.environ)
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Interaction,Target,Current,Measure
from genie_diff_scanner.core.mec import compile_susav2_mec
from genie_diff_scanner.models import mec_general as child
interaction=Interaction(f['probe'],Current(f['current']),Target(f['target'],f['A'],f['Z']),'MEC')
measure=child.MEASURE if f['observable']=='d2Sigma_dTl_dcostheta' else child.PROJECTION_MEASURE
model=compile_susav2_mec(f['spec'],interaction=interaction,observable=f['observable'],measure=measure,numerics=Numerics(**f['numerics']))
p=f['spec']['parameters'];x=jnp.asarray(f['points']);scales=np.maximum(np.abs([p[k] for k in model.free_parameters]),.001);expected=np.asarray(f['expected']);saved=np.asarray(f['jacobian']);den=max(float(np.max(np.abs(expected))),1e-24)
print('Compiled MEC',f['name'],'direct unwrapped batch values, compiled values, full Jacobian, matrix-free products',flush=True)
# __wrapped__ is the existing pure batch, without adding an eager bypass in production.
direct=model.prediction_kernel.__wrapped__(p,x);r=model.evaluate(p,x);raw=model.raw_prediction(p,x)
compiled=np.asarray(model.kernel(p,x));jac=np.asarray(model.jacobian(p,x))
assert np.all(np.asarray(r.value_status)<=1) and np.all(np.asarray(r.gradient_status)<=1)
assert np.all(np.asarray(raw.gradient_status)==np.asarray(direct.gradient_status))
value_error=float(np.max(abs(compiled-expected))/den);direct_error=float(np.max(abs(np.asarray(direct.total)-expected))/den);jac_error=float(np.max(abs(jac-saved)*scales)/den)
assert value_error<3e-10 and direct_error<3e-10 and jac_error<3e-8,(value_error,direct_error,jac_error)
direction=jnp.linspace(-.07,.11,len(model.free_parameters))*scales
original=jax.jacfwd
jax.jacfwd=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Product used dense Jacobian'))
_,tangent=model.jvp(p,x,direction)
adjoints=[]
for cot in np.eye(len(x)):
    _,adj=model.vjp(p,x,cot);adjoints.append(np.asarray(adj))
jax.jacfwd=original
adjoints=np.asarray(adjoints);jvp_error=float(np.max(abs(tangent-saved@direction))/den);vjp_error=float(np.max(abs(adjoints-saved)*scales)/den)
assert jvp_error<3e-8 and vjp_error<3e-8
error=None
if f['observable']=='guard_q0_q3_bin':
    error=np.asarray(r.errors).tolist()
    assert abs(np.asarray(r.errors).item()-f['saved_refinement_difference'])<1e-12*den
process=ctypes.CDLL(None);process._dyld_image_count.restype=ctypes.c_uint32;process._dyld_get_image_name.argtypes=[ctypes.c_uint32];process._dyld_get_image_name.restype=ctypes.c_char_p
images=[process._dyld_get_image_name(i).decode() for i in range(process._dyld_image_count())]
assert not any(forbidden(p) or Path(p).name.startswith(('libGFw','libGPh')) for p in images)
native_modules=[n for n in sys.modules if n.split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')]
reference_reads=[p for p in reads if (forbidden(p) and Path(p)!=asset_path) or ('/audit/' in p and Path(p)!=fixture_path)]
assert not native_modules and not reference_reads and not attempts
source_hashes={str(Path(m.__file__).resolve()):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n,m in tuple(sys.modules.items()) if n.startswith('genie_diff_scanner') and getattr(m,'__file__','').endswith('.py')}
result=dict(passed=True,name=f['name'],parameter_names=model.parameter_names,free_parameters=model.free_parameters,values=compiled.tolist(),direct_unwrapped_values=np.asarray(direct.total).tolist(),evaluation='direct unwrapped batch values plus compiled interface operators',jacobian=jac.tolist(),direction=np.asarray(direction).tolist(),jvp=np.asarray(tangent).tolist(),basis_vjp=adjoints.tolist(),errors=error,value_scaled=value_error,direct_unwrapped_scaled=direct_error,jacobian_scaled=jac_error,jvp_scaled=jvp_error,vjp_scaled=vjp_error,value_status=np.asarray(r.value_status).tolist(),gradient_status=np.asarray(r.gradient_status).tolist(),raw_gradient_status=np.asarray(raw.gradient_status).tolist(),loaded_images=images,native_modules=native_modules,forbidden_attempts=attempts,reference_reads=reference_reads,explicit_asset_reads=sorted(set(p for p in reads if Path(p)==asset_path)),fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),production_source_hashes=source_hashes,isolated=True,cwd=str(Path.cwd().resolve()),home=str(Path.home().resolve()))
temporary=output.with_suffix('.tmp');temporary.write_bytes(gzip.compress((json.dumps(result,indent=2,allow_nan=False)+'\n').encode(),mtime=0));temporary.replace(output)
print('Compiled MEC isolated operators passed',flush=True)
