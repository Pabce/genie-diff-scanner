"""Guarded -I full NN operators with explicit inputs in a fresh HOME/cwd."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(sys.argv[1]).resolve()
ROOT=Path(__file__).resolve().parents[1]
forbidden_roots=('/Users/pbarham/opt/genie-dev','/Users/pbarham/opt/genie-xsec-scan',
 '/Users/pbarham/opt/ROOTEGPythia6','/opt/homebrew/Cellar/root/','/opt/homebrew/opt/root/',
 str(ROOT/'out/reference/'),str(ROOT/'out/reference-deps/'),str(ROOT/'out/external-sources/'))
attempts=[];reads=set()
def forbidden(value):
    if not isinstance(value,(str,bytes)):return False
    name=os.fsdecode(value)
    return any(s in name for s in forbidden_roots) or ('/audit/' in name and str(HERE) not in name) or 'libLHAPDF' in name or 'libAPFEL' in name
def audit(event,args):
    reject=event in ('subprocess.Popen','os.system')
    if event=='import':reject|=str(args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')
    if event in ('open','ctypes.dlopen'):reject|=forbidden(args[0])
    if event=='open' and isinstance(args[0],str):reads.add(args[0])
    if reject:
        attempts.append(dict(event=event,target=str(args[0])));raise RuntimeError(str(attempts[-1]))
sys.addaudithook(audit)
assert sys.flags.isolated and Path.cwd()==HERE/'cwd' and Path.home()==HERE/'home'
assert not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in os.environ)
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import strange_kaon as density,strange_kaon_integrals as model
from genie_diff_scanner.core import Target,Status
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,value):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
fixture=json.loads((HERE/'inputs.json').read_text());vector=jnp.asarray(fixture['vector']);scales=np.asarray(fixture['scales']);expected=fixture['value'];expected_jac=np.asarray(fixture['jacobian'])
c=density.Constants(*fixture['constants']);order=fixture['order']
opts=dict(reaction='NN',target=Target(1000060120,12,6),probe_pdg=14,hit_mass=fixture['hit_mass'],lepton_mass=fixture['lepton_mass'],constants=c,momentum_order=order[0],angular_order=order[1],kaon_order=order[2])
fn=lambda v:model.prediction(dict(zip(density.KEYS,v)),2.,**opts).values
print('Guarded NN full-support value and full six-column Jacobian',flush=True)
prediction=jax.jit(lambda v:model.prediction(dict(zip(density.KEYS,v)),2.,**opts))(vector)
assert int(prediction.value_status[0])==Status.OK and int(prediction.gradient_status[0])==Status.UNQUALIFIED
value=np.asarray(prediction.values);value_error=float(np.max(abs(value-expected))/abs(expected));assert value_error<2e-10
jac=np.asarray(jax.jit(jax.jacfwd(fn))(vector));jac_error=float(np.max(abs(jac[0]-expected_jac)*scales/abs(expected)));assert jac_error<2e-8
tmp=HERE/'partial.tmp.npz';np.savez_compressed(tmp,value=value,jacobian=jac);tmp.replace(HERE/'partial.npz')
save(HERE/'checkpoint.json',dict(stage='value/full-Jac complete',sha256=sha(HERE/'partial.npz'),input_sha256=sha(HERE/'inputs.json')))
direction=jnp.asarray(np.linspace(-.07,.11,6)*scales);cotangent=jnp.asarray([.9])
print('Guarded NN full-support JVP and full VJP',flush=True)
_,tangent=jax.jit(lambda v,d:jax.jvp(fn,(v,),(d,)))(vector,direction)
adjoint=jax.jit(lambda v:jax.vjp(fn,v)[1](cotangent)[0])(vector)
jvp_expected=expected_jac@np.asarray(direction);vjp_expected=.9*expected_jac
jvp_error=float(np.max(abs(tangent-jvp_expected))/abs(expected));vjp_error=float(np.max(abs(np.asarray(adjoint)-vjp_expected)*scales/abs(expected)))
assert jvp_error<2e-8 and vjp_error<2e-8 and np.asarray(adjoint).shape==(6,)
lhs=float(jnp.vdot(tangent,cotangent));rhs=float(jnp.vdot(direction,adjoint));term=float(np.sum(abs(np.asarray(direction)*vjp_expected)));dot_error=abs(lhs-rhs)/term;assert dot_error<2e-10
np.savez_compressed(HERE/'operators.npz',value=value,jacobian=jac,jvp=np.asarray(tangent),vjp=np.asarray(adjoint),direction=np.asarray(direction),cotangent=np.asarray(cotangent),scales=scales)
process=ctypes.CDLL(None);process._dyld_image_count.restype=ctypes.c_uint32;process._dyld_get_image_name.argtypes=[ctypes.c_uint32];process._dyld_get_image_name.restype=ctypes.c_char_p
images=[process._dyld_get_image_name(i).decode() for i in range(process._dyld_image_count())]
native_images=[p for p in images if forbidden(p) or Path(p).name.startswith(('libGFw','libGPh'))]
native_modules=[p for p in sys.modules if p.split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')]
assert not attempts and not native_images and not native_modules
sources={str(Path(module.__file__).resolve()):sha(module.__file__) for name,module in tuple(sys.modules.items()) if name.startswith('genie_diff_scanner') and getattr(module,'__file__',None) and str(module.__file__).endswith('.py')}
save(HERE/'result.json',dict(passed=True,python_isolated=True,fresh_home=str(Path.home()),fresh_cwd=str(Path.cwd()),
    value_error=value_error,full_jacobian_error=jac_error,jvp_error=jvp_error,full_vjp_error=vjp_error,
    conditioned_dot_error=dot_error,operators_sha256=sha(HERE/'operators.npz'),input_sha256=sha(HERE/'inputs.json'),
    forbidden_attempts=attempts,native_images=native_images,native_modules=native_modules,
    forbidden_reads=sorted(p for p in reads if forbidden(p)),loaded_images=images,environment=dict(os.environ),
    sources=sources,scope='Bounded six-XML execution/operator check; raw production gradients remain unqualified'))
(HERE/'partial.npz').unlink();(HERE/'checkpoint.json').unlink()
print('Guarded NN full-support operators passed',flush=True)
