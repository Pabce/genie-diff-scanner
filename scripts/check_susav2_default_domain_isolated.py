#!/usr/bin/env python3
"""Isolated full-domain raw-kernel operator worker; explicit original tensor only."""
import ctypes,gzip,hashlib,json,os,sys
from pathlib import Path
fixture_path=Path(sys.argv[1]).resolve();output=Path(sys.argv[2]).resolve();mode=sys.argv[3]
f=json.loads(fixture_path.read_text());asset_path=Path(f['asset']['path']).resolve()
ROOT=Path(__file__).resolve().parents[1];reads=[];attempts=[]
forbidden_roots=('/Users/pbarham/opt/genie-dev','/Users/pbarham/opt/genie-xsec-scan','/Users/pbarham/opt/ROOTEGPythia6','/opt/homebrew/Cellar/root/','/opt/homebrew/opt/root/',str(ROOT/'out/reference'),str(ROOT/'out/external-sources'))
def forbidden(path):
    return any(p in path for p in forbidden_roots) or any(p in path for p in ('libAPFEL','libLHAPDF'))
def audit(event,args):
    reject=event in ('subprocess.Popen','os.system','os.posix_spawn','os.fork')
    if event=='import':reject |= str(args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')
    if event in ('open','ctypes.dlopen') and isinstance(args[0],(str,bytes)):
        path=Path(os.fsdecode(args[0])).resolve()
        reading=event=='open' and (args[1] is None or (isinstance(args[1],str) and not any(x in args[1] for x in ('w','a','x'))))
        if reading:reads.append(str(path))
        reject |= forbidden(str(path)) and not (reading and path==asset_path)
        if reading:reject |= '/audit/' in str(path) and path!=fixture_path
    if reject:
        attempts.append(dict(event=event,target=str(args[0])));raise RuntimeError('Forbidden native-free operation: '+str(attempts[-1]))
sys.addaudithook(audit)
assert sys.flags.isolated and Path.cwd().resolve()==Path(os.environ['HOME']).resolve()
assert not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in os.environ)
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import qel_tensor_totals as model,qel_susav2_general as point
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
p=f['profile'];profile=point.Profile(Target(40,18),11,p['hit_pdg'],'SuSA',1000200400,1000060120)
asset=point.load_tensor(asset_path,profile,expected_sha256=f['asset']['sha256'],policy=f['asset']['policy'])
keys=f['keys'];x=jnp.asarray([f['parameters'][k] for k in keys]);rule=gauss_legendre(8)
def raw(v):
    return model.integral(asset.tensor,profile,dict(zip(keys,v)),f['energy'],rule,**f['constants'])
fn=lambda v:raw(v).total
want=f['expected']['value'];gradient=np.asarray(f['expected']['gradient']);scales=np.maximum(abs(np.asarray(x)),.01);direction=jnp.linspace(-.07,.11,len(keys))*scales
result=dict(mode=mode,name=f['name'],keys=keys,passed=False)
print('Isolated full/default-domain SuSAv2',f['name'],mode,'running',flush=True)
if mode in ('direct','jit'):
    prediction=raw(x) if mode=='direct' else jax.jit(raw)(x)
    values=np.asarray(prediction.total);value=float(values)
    assert np.all(np.asarray(prediction.value_status)<=1)
    assert np.all(np.asarray(prediction.gradient_status)==7)
    error=abs(value-want)/abs(want)
    result.update(value=value,value_status=np.asarray(prediction.value_status).tolist(),gradient_status=np.asarray(prediction.gradient_status).tolist(),scaled_error=error)
elif mode=='jacobian':
    got=np.asarray(jax.jit(jax.jacfwd(fn))(x));error=float(np.max(abs(got-gradient)*scales)/abs(want));result.update(gradient=got.tolist(),scaled_error=error)
elif mode in ('jvp','vjp'):
    def reject_dense(*_args,**_kwargs):raise AssertionError('Product path used dense Jacobian')
    jax.jacfwd=reject_dense;jax.jacrev=reject_dense
    if mode=='jvp':
        primal,tangent=jax.jit(lambda v,d:jax.jvp(fn,(v,),(d,)))(x,direction)
        got=float(tangent);expected=float(gradient@np.asarray(direction));error=abs(got-expected)/abs(want)
        result.update(value=float(primal),direction=np.asarray(direction).tolist(),jvp=got,expected=expected,scaled_error=error)
    else:
        def apply(v):
            primal,pullback=jax.vjp(fn,v)
            return primal,pullback(jnp.asarray(1.))[0]
        primal,adjoint=jax.jit(apply)(x);got=np.asarray(adjoint);error=float(np.max(abs(got-gradient)*scales)/abs(want));result.update(value=float(primal),cotangent=1.,vjp=got.tolist(),scaled_error=error)
else:raise ValueError('Unknown operator mode')
assert error<3e-8,result
process=ctypes.CDLL(None);process._dyld_image_count.restype=ctypes.c_uint32;process._dyld_get_image_name.argtypes=[ctypes.c_uint32];process._dyld_get_image_name.restype=ctypes.c_char_p
images=[process._dyld_get_image_name(i).decode() for i in range(process._dyld_image_count())]
assert not any(forbidden(p) or Path(p).name.startswith(('libGFw','libGPh')) for p in images)
native_modules=[n for n in sys.modules if n.split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')]
reference_reads=[p for p in reads if (forbidden(p) and Path(p)!=asset_path) or ('/audit/' in p and Path(p)!=fixture_path)]
assert not native_modules and not reference_reads and not attempts
source_hashes={str(Path(m.__file__).resolve()):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n,m in tuple(sys.modules.items()) if n.startswith('genie_diff_scanner') and getattr(m,'__file__','').endswith('.py')}
result.update(passed=True,loaded_images=images,native_modules=native_modules,forbidden_attempts=attempts,reference_reads=reference_reads,explicit_asset_reads=sorted(set(p for p in reads if Path(p)==asset_path)),fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),production_source_hashes=source_hashes,isolated=True,cwd=str(Path.cwd().resolve()),home=str(Path.home().resolve()))
temporary=output.with_suffix('.tmp');temporary.write_bytes(gzip.compress((json.dumps(result,indent=2,allow_nan=False)+'\n').encode(),mtime=0));temporary.replace(output)
print('Isolated full/default-domain SuSAv2',f['name'],mode,'passed',flush=True)
