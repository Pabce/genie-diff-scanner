"""Isolated bounded GVLE operator worker; only an explicit fixture is input."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
FIXTURE=Path(sys.argv[1]).resolve();OUTPUT=Path(sys.argv[2]).resolve();MODE=sys.argv[3]
allowed={str(FIXTURE),str(OUTPUT),str(Path(__file__).resolve())}
attempts=[];reads=set()
def forbidden(path):
    if not isinstance(path,(str,bytes)):return False
    p=os.fsdecode(path)
    if p in allowed:return False
    return (any(s in p for s in ('/genie-dev/','/genie-xsec-scan/','/ROOTEGPythia6/','/Cellar/root/','/opt/root/','libLHAPDF','libAPFEL'))
        or ('/audit/' in p) or (str(ROOT)+'/' in p and not p.startswith((str(ROOT/'src')+'/',str(Path(sys.prefix).resolve())+'/'))))
def audit(event,args):
    reject=event in ('subprocess.Popen','os.system')
    if event=='import':reject|=str(args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')
    if event in ('open','ctypes.dlopen'):reject|=forbidden(args[0])
    if event=='open' and isinstance(args[0],str):reads.add(args[0])
    if reject:
        attempts.append(dict(event=event,target=str(args[0])));raise RuntimeError('Forbidden standalone access: '+str(attempts[-1]))
sys.addaudithook(audit)
assert sys.flags.isolated
assert not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in os.environ)
sys.path.insert(0,str(ROOT/'src'))
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import tune_gvle_flavors as model,ibd
data=json.loads(FIXTURE.read_text());v=jnp.asarray(data['vector'])
const=ibd.Constants(**data['constants']);ps=ibd.PhaseSpace(**data['phase_space'])
def f(x):
    p=({'ibd':dict(zip(ibd.KEYS,x[:6])),'nue':{'WeinbergAngle':x[6]}} if data['probe']==-12 else {'nue':{'WeinbergAngle':x[0]}})
    result=model.native_totals(p,jnp.asarray(data['energies']),constants=const,phase_space=ps,order=64,probe=data['probe'])
    return jnp.concatenate((result.values,result.total[None,:]),axis=0).reshape(-1)
direction=jnp.asarray([1.,-2.,3.,-4.,5.,-6.,7.])/7 if v.size==7 else jnp.ones(1)
if MODE=='eager':result=f(v)
elif MODE=='jit':result=jax.jit(f)(v)
elif MODE=='jvp':result=jax.jit(lambda x:jax.jvp(f,(x,),(direction,))[1])(v)
elif MODE=='vjp':
    def full(x):
        value,pullback=jax.vjp(f,x)
        return jax.vmap(lambda cot:pullback(cot)[0])(jnp.eye(value.size))
    result=jax.jit(full)(v)
else:raise ValueError(MODE)
result=np.asarray(result);assert np.isfinite(result).all()
dyld=ctypes.CDLL(None);dyld._dyld_image_count.restype=ctypes.c_uint32
dyld._dyld_get_image_name.argtypes=[ctypes.c_uint32];dyld._dyld_get_image_name.restype=ctypes.c_char_p
images=[dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
assert not any(forbidden(p) or Path(p).name.startswith(('libGFw','libGPh')) for p in images)
native_modules=[p for p in sys.modules if p.split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')]
assert not attempts and not native_modules
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={str(Path(m.__file__).relative_to(ROOT)):sha(m.__file__) for k,m in tuple(sys.modules.items())
    if k.startswith('genie_diff_scanner') and getattr(m,'__file__',None) and str(m.__file__).endswith('.py')}
receipt=dict(mode=MODE,values=result.tolist(),direction=direction.tolist(),loaded_images=images,
    production_source_hashes=sources,jax=jax.__version__,x64=bool(jax.config.jax_enable_x64),native_free=True,
    fixture_sha256=sha(FIXTURE),worker_sha256=sha(__file__),python_isolated=bool(sys.flags.isolated),
    environment=dict(os.environ),forbidden_attempts=attempts,native_modules=native_modules,
    reference_repository_reads=sorted(p for p in reads if forbidden(p)))
OUTPUT.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
print('GVLE isolated '+MODE+' complete; no native modules/images/reference reads',flush=True)
