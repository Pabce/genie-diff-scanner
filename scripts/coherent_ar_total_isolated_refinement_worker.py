#!/usr/bin/env python3
"""One isolated raw composite AR total operator; inputs are explicitly declared."""
import ctypes,hashlib,json,os,sys,threading,time
from pathlib import Path
fixture_path=Path(sys.argv[1]).resolve();output=Path(sys.argv[2]).resolve();mode=sys.argv[3]
assert mode in ('direct','jit','jac','jvp','vjp')
ROOT=Path(__file__).resolve().parents[1]
forbidden_roots=('/Users/pbarham/opt/genie-dev','/Users/pbarham/opt/genie-xsec-scan','/opt/homebrew/Cellar/root/','/opt/homebrew/opt/root/','/out/reference/','/out/reference-deps/','/out/external-sources/','/src/genie_diff_scanner/assets/')
attempts=[]
def forbidden(path):return isinstance(path,(str,bytes)) and any(p in os.fsdecode(path) for p in forbidden_roots)
def audit(event,args):
    reject=event in ('subprocess.Popen','os.system')
    if event=='import':reject |= str(args[0]).split('.')[0] in ('ROOT','cppyy','genie','pyroot')
    if event in ('open','ctypes.dlopen'):
        reject |= forbidden(args[0])
        if isinstance(args[0],(str,bytes)):
            reject |= Path(os.fsdecode(args[0])).suffix.lower() in ('.root','.npz','.npy','.h5','.hdf5','.xml','.dat')
    if reject:attempts.append([event,str(args[0])]);raise RuntimeError(str(attempts[-1]))
sys.addaudithook(audit)
assert not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in os.environ)
stop=threading.Event();started=time.monotonic()
def pulse():
    while not stop.wait(20):print('Isolated AR total',mode,'active',round(time.monotonic()-started),'s; declared fixture only',flush=True)
threading.Thread(target=pulse,daemon=True).start()
try:
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    import numpy as np
    from genie_diff_scanner.models import coherent_ar_total_composite as model,coherent_ar_current as current,coherent_ar_eikonal as optical,coherent_ar_nucleus as nucleus,coherent_ar_wrapper as wrapper,coherent_ar
    from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
    fixture=json.loads(fixture_path.read_text());h=fixture['header'];meta=fixture['metadata']
    options=dict(mass_number=12,charge=6,current='NC',probe_sign=1,target_mass=meta['target_mass'],lepton_mass=meta['lepton_mass'],direct_lepton_mass=meta['direct_lepton_mass'],pion_mass=meta['direct_pion_mass'],geometry=nucleus.native_geometry(12),constants=current.Constants(optical=optical.Constants(**h['constants']),**h['current_constants']),electroweak=coherent_ar.Electroweak(**h['electroweak']),wrapper_constants=wrapper.Constants(**h['wrapper_constants']),normalization_rule=gauss_legendre(128),polar_rule=gauss_legendre(fixture['polar_order']))
    er=model.panel_rule(fixture['energy_orders']);qr=gauss_legendre(fixture['transfer_order'])
    fn=model.incident_energy_operator(er,qr,panel=fixture.get('panel'),transfer_scale=fixture['transfer_scale'],**options)
    energy=jnp.asarray(fixture['energy']);gradient=None;print('Isolated AR total starting',mode,fixture['energy_orders'],fixture['transfer_order'],flush=True)
    if mode=='direct':value=fn(energy)
    elif mode=='jit':value=jax.jit(fn)(energy)
    elif mode=='jac':value,gradient=jax.jit(lambda e:(fn(e),jax.jacfwd(fn)(e)))(energy)
    elif mode=='jvp':value,gradient=jax.jit(lambda e:jax.jvp(fn,(e,),(jnp.asarray(1.),)))(energy)
    else:value,gradient=jax.jit(lambda e:(fn(e),jax.vjp(fn,e)[1](jnp.asarray(1.))[0]))(energy)
    value=float(value);gradient=None if gradient is None else float(gradient)
    assert np.isfinite(value) and (gradient is None or np.isfinite(gradient))
    if fixture.get('expected_value') is None:
        assert fixture.get('purpose')=='pure numerical rule refinement'
        relative=None
    else:
        relative=abs(value-fixture['expected_value'])/abs(fixture['expected_value']);assert relative<3e-7,(relative,value)
    process=ctypes.CDLL(None);process._dyld_image_count.restype=ctypes.c_uint32;process._dyld_get_image_name.argtypes=[ctypes.c_uint32];process._dyld_get_image_name.restype=ctypes.c_char_p
    images=[process._dyld_get_image_name(i).decode() for i in range(process._dyld_image_count())]
    native_images=[p for p in images if forbidden(p) or Path(p).name.startswith(('libGFw','libGPh'))]
    native_modules=[p for p in sys.modules if p.split('.')[0] in ('ROOT','cppyy','genie','pyroot')]
    assert not native_images and not native_modules and not attempts
    sources={str(Path(m.__file__).relative_to(ROOT)):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for name,m in tuple(sys.modules.items()) if name.startswith('genie_diff_scanner') and getattr(m,'__file__',None) and str(m.__file__).endswith('.py')}
    result=dict(passed=True,mode=mode,panel=fixture.get('panel'),value=value,energy_derivative=gradient,native_relative=relative,native_compared=relative is not None,seconds=time.monotonic()-started,python_isolated=bool(sys.flags.isolated),environment=dict(os.environ),native_images=native_images,native_modules=native_modules,forbidden_attempts=attempts,loaded_images=images,production_source_hashes=sources,fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),qualified_total=False)
    temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temporary.replace(output)
    print('Isolated AR total operator checkpoint',mode,result['seconds'],'s',flush=True)
finally:stop.set()
