#!/usr/bin/env python3
"""Isolated finite-dark-DIS eager/JIT/JVP/full-VJP proof; explicit input only."""
import ctypes,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];fixture_path=Path(sys.argv[1]).resolve();HERE=fixture_path.parent
forbidden_roots=('/Users/pbarham/opt/genie-dev','/Users/pbarham/opt/genie-xsec-scan','/Users/pbarham/opt/ROOTEGPythia6','/opt/homebrew/Cellar/root/','/opt/homebrew/opt/root/',str(ROOT/'out/reference/'),str(ROOT/'out/reference-deps/'),str(ROOT/'out/external-sources/'))
attempts=[];reads=set()
def forbidden(value):
    if not isinstance(value,(str,bytes)):return False
    name=os.fsdecode(value)
    return any(s in name for s in forbidden_roots) or ('/audit/' in name and str(HERE) not in name) or 'libAPFEL' in name or 'libLHAPDF' in name

def audit(event,args):
    reject=event in ('subprocess.Popen','os.system')
    if event=='import':reject |= str(args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')
    if event in ('open','ctypes.dlopen'):reject |= forbidden(args[0])
    if event=='open' and isinstance(args[0],str):reads.add(args[0])
    if reject:
        attempts.append(dict(event=event,target=str(args[0])));raise RuntimeError('Forbidden standalone operation '+str(attempts[-1]))

sys.addaudithook(audit)
assert sys.flags.isolated and not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in os.environ)
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Target
from genie_diff_scanner.models import dark_dis_integrals as model,dis_structure as sf
f=json.loads(fixture_path.read_text());asset=Path(f['asset_path']);assert hashlib.sha256(asset.read_bytes()).hexdigest()==f['asset_sha256'];grid=prepare(load(asset));v=jnp.asarray(f['vector']);names=f['names'];options=f['options'];options['target']=Target(**options['target']);options['constants']=sf.Constants(**options['constants'])
def fn(v):
    p={g:{k:v[i] for i,(gg,k) in enumerate(names) if gg==g} for g in ('cross_section','structure','pdf')}
    return model.integral(grid,p,f['energy'],w_bounds=f['w_bounds'],q2_bounds=f['q2_bounds'],q_order=f['q_order'],x_order=f['x_order'],**options).values

print('Finite dark DIS isolated eager/JIT',flush=True)
expected=np.atleast_1d(f['value']);jac=np.asarray(f['jacobian'])[None,:];scales=np.asarray(f['scales']);den=max(abs(float(expected[0])),1e-25)
eager=np.asarray(fn(v));compiled=np.asarray(jax.jit(fn)(v));assert max(float(np.max(abs(eager-expected))),float(np.max(abs(compiled-expected))))/den<3e-10
print('Finite dark DIS isolated JVP and full VJP',flush=True)
direction=jnp.linspace(-.07,.11,len(v))*scales;cotangent=jnp.array([1.3])
_,tangent=jax.jit(lambda v,d:jax.jvp(fn,(v,),(d,)))(v,direction);adjoint=jax.jit(jax.grad(lambda v:jnp.vdot(fn(v),cotangent)))(v)
ejvp=jac@np.asarray(direction);evjp=jac.T@np.asarray(cotangent);je=float(np.max(abs(tangent-ejvp))/den);ve=float(np.max(abs(adjoint-evjp)*scales)/den);assert je<2e-8 and ve<2e-8
lhs=float(jnp.vdot(tangent,cotangent));rhs=float(jnp.vdot(direction,adjoint));terms=float(np.sum(abs(np.asarray(direction)*evjp)));assert abs(lhs-rhs)/max(terms,1e-300)<2e-10
operators=HERE/(fixture_path.stem+'-operators.npz');np.savez_compressed(operators,eager=eager,compiled=compiled,direction=np.asarray(direction),cotangent=np.asarray(cotangent),jvp=np.asarray(tangent),vjp=np.asarray(adjoint),saved_jacobian=jac,expected=expected,scales=scales)
process=ctypes.CDLL(None);process._dyld_image_count.restype=ctypes.c_uint32;process._dyld_get_image_name.argtypes=[ctypes.c_uint32];process._dyld_get_image_name.restype=ctypes.c_char_p
images=[process._dyld_get_image_name(i).decode() for i in range(process._dyld_image_count())];native_images=[p for p in images if forbidden(p) or Path(p).name.startswith(('libGFw','libGPh'))];native_modules=[p for p in sys.modules if p.split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')];assert not native_images and not native_modules and not attempts
sources={str(Path(m.__file__).resolve()):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n,m in tuple(sys.modules.items()) if n.startswith('genie_diff_scanner') and getattr(m,'__file__','').endswith('.py')}
result=dict(passed=True,profile=f['profile'],coordinates=len(v),value=float(compiled[0]),jvp_scaled=je,vjp_scaled=ve,lhs=lhs,rhs=rhs,term_scale=terms,operators_sha256=hashlib.sha256(operators.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),production_source_hashes=sources,python_isolated=bool(sys.flags.isolated),environment=dict(os.environ),forbidden_attempts=attempts,native_images=native_images,native_modules=native_modules,loaded_images=images,reference_reads=sorted(p for p in reads if forbidden(p)))
(HERE/(fixture_path.stem+'-result.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('Finite dark DIS isolated passed',flush=True)
