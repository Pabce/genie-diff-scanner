#!/usr/bin/env python3
"""Direct unwrapped batch evaluation, distinct from compiled interface dispatch."""
import ctypes,gzip,hashlib,json,os,sys
from pathlib import Path
fixture_path=Path(sys.argv[1]).resolve();output=Path(sys.argv[2]).resolve()
f=json.loads(fixture_path.read_text());asset_path=Path(f['spec']['assets'][0]['path']).resolve()
ROOT=Path(__file__).resolve().parents[1];attempts=[];reads=[]
forbidden_roots=('/Users/pbarham/opt/genie-dev','/Users/pbarham/opt/genie-xsec-scan','/Users/pbarham/opt/ROOTEGPythia6','/opt/homebrew/Cellar/root/','/opt/homebrew/opt/root/',str(ROOT/'out/reference'),str(ROOT/'out/external-sources'))
def forbidden(name):return any(p in name for p in forbidden_roots) or any(x in name for x in ('libAPFEL','libLHAPDF'))
def audit(event,args):
    reject=event in ('subprocess.Popen','os.system','os.posix_spawn','os.fork')
    if event=='import':reject |= str(args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')
    if event in ('open','ctypes.dlopen') and isinstance(args[0],(str,bytes)):
        resolved=Path(os.fsdecode(args[0])).resolve();reading=event=='open' and (args[1] is None or (isinstance(args[1],str) and not any(x in args[1] for x in ('w','a','x'))))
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
from genie_diff_scanner.core.contracts import Interaction,Target,Current,Status,Measure
from genie_diff_scanner.core.susav2 import compile_susav2_qe
interaction=Interaction(f['probe'],Current(f['current']),Target(f['target'],f['A'],f['Z']),'QEL',f['hit']);measure=Measure(tuple(f['measure']['coordinates']),f['measure']['units'],f['measure']['normalization'],f['measure']['kind'],f['measure']['support_description'])
model=compile_susav2_qe(f['spec'],interaction=interaction,observable=f['observable'],measure=measure,numerics=Numerics(**f['numerics']))
p=f['spec']['parameters'];x=jnp.asarray(f['points'])
print('Direct unwrapped batch evaluation:',f['name'],'; raw family body, no outer batch jit, no AD rerun',flush=True)
raw=model.prediction_kernel.__wrapped__(p,x)
value=np.asarray(raw.total);expected=np.asarray(f['expected']);den=max(float(np.max(abs(expected))),1e-300);error=float(np.max(abs(value-expected))/den)
assert error<3e-10 and np.all(np.asarray(raw.value_status)<=1) and np.all(np.asarray(raw.gradient_status)==Status.UNQUALIFIED)
process=ctypes.CDLL(None);process._dyld_image_count.restype=ctypes.c_uint32;process._dyld_get_image_name.argtypes=[ctypes.c_uint32];process._dyld_get_image_name.restype=ctypes.c_char_p
images=[process._dyld_get_image_name(i).decode() for i in range(process._dyld_image_count())];assert not any(forbidden(p) or Path(p).name.startswith(('libGFw','libGPh')) for p in images)
native_modules=[n for n in sys.modules if n.split('.')[0] in ('ROOT','cppyy','genie','pyroot','lhapdf','apfel')];reference_reads=[p for p in reads if (forbidden(p) and Path(p)!=asset_path) or ('/audit/' in p and Path(p)!=fixture_path)]
assert not native_modules and not reference_reads and not attempts
sources={str(Path(m.__file__).resolve()):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for n,m in tuple(sys.modules.items()) if n.startswith('genie_diff_scanner') and getattr(m,'__file__','').endswith('.py')}
r=dict(passed=True,name=f['name'],evaluation='direct unwrapped batch evaluation',values=value.tolist(),value_scaled=error,value_status=np.asarray(raw.value_status).tolist(),raw_gradient_status=np.asarray(raw.gradient_status).tolist(),loaded_images=images,native_modules=native_modules,forbidden_attempts=attempts,reference_reads=reference_reads,explicit_asset_reads=sorted(set(p for p in reads if Path(p)==asset_path)),fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),production_source_hashes=sources,isolated=True,cwd=str(Path.cwd().resolve()),home=str(Path.home().resolve()))
tmp=output.with_suffix('.tmp');tmp.write_bytes(gzip.compress((json.dumps(r,indent=2,allow_nan=False)+'\n').encode(),mtime=0));tmp.replace(output);print('Direct unwrapped batch value passed',flush=True)
