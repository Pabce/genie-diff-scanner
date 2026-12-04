"""Guarded -I component-flux worker; fixture is its only non-source input."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
FIXTURE=Path(sys.argv[1]).resolve();OUTPUT=Path(sys.argv[2]).resolve();MODE=sys.argv[3]
allowed={str(FIXTURE),str(OUTPUT),str(Path(__file__).resolve())};reads=set();attempts=[];process_events=[]
def forbidden(path):
    if not isinstance(path,(str,bytes,os.PathLike)):return False
    p=os.path.realpath(os.fsdecode(path))
    if p in allowed or p==str(ROOT/'src'):return False
    return (any(s in p for s in ('/genie-dev/','/genie-xsec-scan/','/ROOTEGPythia6/','/Cellar/root/','/opt/root/','libLHAPDF','libAPFEL'))
        or '/audit/' in p or '/reference/' in p or
        (p.startswith(str(ROOT)+'/') and not p.startswith((str(ROOT/'src')+'/',str(Path(sys.prefix).resolve())+'/'))))
def audit(event,args):
    process=event in ('subprocess.Popen','os.system','os.posix_spawn','os.spawn','os.exec')
    reject=process or event in ('socket.connect','socket.getaddrinfo')
    if process:process_events.append(event)
    if event=='import':reject|=str(args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')
    if event in ('open','ctypes.dlopen','os.listdir','os.scandir'):reject|=forbidden(args[0])
    if event=='open' and isinstance(args[0],(str,bytes)):reads.add(os.path.realpath(os.fsdecode(args[0])))
    if reject:
        attempts.append(dict(event=event,target=str(args[0])));raise RuntimeError('Forbidden standalone access: '+str(attempts[-1]))
sys.addaudithook(audit)
assert sys.flags.isolated and Path.cwd()!=ROOT and Path.cwd()==Path(os.environ['HOME'])
assert set(os.environ)<={'PATH','HOME','TMPDIR','JAX_ENABLE_X64','XLA_PYTHON_CLIENT_PREALLOCATE','LC_CTYPE','__CF_USER_TEXT_ENCODING'}
sys.path.insert(0,str(ROOT/'src'))
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core import Numerics
from genie_diff_scanner.observables.component_flux_mixture import compile_component_flux_mixture,compile_gvle_h1_native_sum
fixture=json.loads(FIXTURE.read_text())
def freeze(v):return tuple(freeze(x) for x in v) if isinstance(v,list) else v
parameters={freeze(k):v for k,v in fixture['parameters']};direction=jnp.asarray(fixture['direction']);cases={}
for exposure in (False,True):
    child=compile_gvle_h1_native_sum(ibd_spec=fixture['ibd_spec'],nue_spec=fixture['nue_spec'],numerics=Numerics(fixture['inner_order'],1e-7,1e-30))
    obj=compile_component_flux_mixture({'H1':child},required_targets=('H1',),flux_knots=fixture['knots'],
        normalize_flux=not exposure,normalize_targets=not exposure,flux_units='cm^-2 GeV^-1' if exposure else None,
        numerics=Numerics(fixture['outer_order'],2e-8,1e-30))
    names=obj.parameter_names;vector=jnp.asarray([parameters[k] for k in names]);bins=jnp.empty((1,0))
    def raw(v):
        component=obj.operator.kernel(dict(zip(names,v)),bins)
        return jnp.concatenate((component,jnp.sum(component,keepdims=True)))
    # Public component/status and full safety derivatives are always exercised
    # before any JIT/JVP/VJP result is compared, in each fresh guarded process.
    prediction=obj.evaluate(parameters,[[]]);public_jac=np.asarray(obj.jacobian(parameters,[[]]))
    if MODE=='eager':value=raw(vector);jac=jax.jacfwd(raw)(vector)
    elif MODE=='jit':value=jax.jit(raw)(vector);jac=jax.jit(jax.jacfwd(raw))(vector)
    elif MODE=='full_jacobian':value=raw(vector);jac=jax.jit(jax.jacfwd(raw))(vector)
    elif MODE=='jvp':
        value,directional=jax.jit(lambda v:jax.jvp(raw,(v,),(direction,)))(vector)
        # All coordinate basis directions, preserving both leaf rows and sum.
        jac=jnp.stack([jax.jit(lambda v,d=d:jax.jvp(raw,(v,),(d,))[1])(vector) for d in jnp.eye(len(vector))],axis=1)
        public_directional=np.asarray(obj.jvp(parameters,[[]],direction)[1])
        np.testing.assert_allclose(public_directional,np.asarray(directional[-1:]),rtol=2e-11,atol=1e-30)
    elif MODE=='vjp':
        def full(v):
            value,pull=jax.vjp(raw,v)
            return value,jax.vmap(lambda cot:pull(cot)[0])(jnp.eye(value.size))
        value,jac=jax.jit(full)(vector)
        public_pull=np.asarray(obj.vjp(parameters,[[]],[1.])[1])
        np.testing.assert_allclose(public_pull,np.asarray(jac[-1]),rtol=2e-11,atol=1e-30)
    else:raise ValueError(MODE)
    value=np.asarray(value);jac=np.asarray(jac)
    assert np.isfinite(value).all() and np.isfinite(jac).all()
    np.testing.assert_allclose(prediction.values[:,0],value[:2],rtol=2e-11,atol=1e-30)
    np.testing.assert_allclose(public_jac,jac[-1:],rtol=2e-11,atol=1e-30)
    row=dict(values=value.tolist(),jacobian=jac.tolist(),public_total_jacobian=public_jac.tolist(),
        units=obj.measure.units,normalization=obj.measure.normalization)
    if MODE=='jvp':row['directional']=np.asarray(directional).tolist()
    if not exposure:np.testing.assert_array_equal(jac[:,-1],0.)
    cases['exposure' if exposure else 'normalized']=row
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
source_hashes={str(Path(m.__file__).resolve()):sha(m.__file__) for k,m in tuple(sys.modules.items()) if k.startswith('genie_diff_scanner') and getattr(m,'__file__',None)}
assert {str(Path(path).relative_to(ROOT)):h for path,h in source_hashes.items()}==fixture['processing_sources']
dyld=ctypes.CDLL(None);dyld._dyld_image_count.restype=ctypes.c_uint32
dyld._dyld_get_image_name.argtypes=[ctypes.c_uint32];dyld._dyld_get_image_name.restype=ctypes.c_char_p
images=[dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
assert not any(forbidden(p) or Path(p).name.startswith(('libGFw','libGPh')) for p in images)
native_modules=[k for k in sys.modules if k.split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')]
assert not attempts and not process_events and not native_modules
receipt=dict(mode=MODE,cases=cases,production_closure=source_hashes,fixture_sha256=sha(FIXTURE),worker_sha256=sha(__file__),
    python_isolated=bool(sys.flags.isolated),environment=dict(os.environ),cwd=str(Path.cwd()),loaded_images=images,
    forbidden_attempts=attempts,process_events=process_events,native_modules=native_modules,
    opened_paths=sorted(reads),forbidden_reads=sorted(p for p in reads if forbidden(p)),jax=jax.__version__,x64=jax.config.x64_enabled)
OUTPUT.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
print('Guarded component flux '+MODE+' complete: component-first normalized and exposure operators',flush=True)
