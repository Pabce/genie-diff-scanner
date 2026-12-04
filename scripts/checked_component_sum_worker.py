"""Isolated native-free checked-sum replay; fixture is the only audit input."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
allowed = {str(FIXTURE), str(Path(__file__).resolve())}
reads = set()
attempts = []
process_events = []


def forbidden(path):
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False
    p = os.path.realpath(os.fsdecode(path))
    if p in allowed or p == str(OUT) or p.startswith(str(OUT)+'/') or p == str(ROOT/'src'):
        return False
    return (any(s in p for s in ('/genie-dev/', '/genie-xsec-scan/', '/ROOTEGPythia6/',
        '/Cellar/root/', '/opt/root/', 'libLHAPDF', 'libAPFEL')) or '/audit/' in p or '/reference/' in p or
        (p.startswith(str(ROOT)+'/') and not p.startswith((str(ROOT/'src')+'/', str(Path(sys.prefix).resolve())+'/'))))


def audit(event, args):
    process = event in ('subprocess.Popen', 'os.system', 'os.posix_spawn', 'os.spawn', 'os.exec')
    reject = process or event in ('socket.connect', 'socket.getaddrinfo')
    if process:
        process_events.append(event)
    if event == 'import':
        reject |= str(args[0]).split('.')[0] in ('ROOT', 'cppyy', 'genie', 'pyroot', 'lhapdf', 'apfel')
    if event in ('open', 'ctypes.dlopen', 'os.listdir', 'os.scandir'):
        reject |= forbidden(args[0])
    if event == 'open' and isinstance(args[0], (str, bytes)):
        reads.add(os.path.realpath(os.fsdecode(args[0])))
    if reject:
        attempts.append(dict(event=event, target=str(args[0])))
        raise RuntimeError('Forbidden standalone access: '+str(attempts[-1]))


sys.addaudithook(audit)
assert sys.flags.isolated and Path.cwd() == Path(os.environ['HOME']) and Path.cwd() != ROOT
assert set(os.environ) <= {'PATH', 'HOME', 'TMPDIR', 'JAX_ENABLE_X64', 'XLA_PYTHON_CLIENT_PREALLOCATE', 'LC_CTYPE', '__CF_USER_TEXT_ENCODING'}
sys.path.insert(0, str(ROOT/'src'))
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.checked_composition import compile_checked_sum
from genie_diff_scanner.observables.component_flux_mixture import compile_gvle_h1_native_sum

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
fixture = json.loads(FIXTURE.read_text())
identity = dict(fixture_sha256=sha(FIXTURE), worker_sha256=sha(__file__))
for relative, digest in fixture['source_sha256'].items():
    assert sha(ROOT/relative) == digest, relative


def atomic(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def checkpoint(label, action):
    path = OUT/(label+'.json')
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['identity'] != identity:
            bridge = json.loads((OUT/'bookkeeping-resume-bridge.json').read_text())
            assert bridge['new_worker_sha256'] == identity['worker_sha256']
            assert bridge['fixture_sha256'] == identity['fixture_sha256']
            assert saved['identity'] == dict(identity, worker_sha256=bridge['old_worker_sha256'])
            assert bridge['reused_checkpoint_sha256'][path.name] == sha(path)
            assert sha(OUT/'worker-before-bookkeeping-repair.py') == bridge['old_worker_sha256']
        print('Resume verified '+label, flush=True)
        return saved['result']
    print('Starting '+label, flush=True)
    result = action()
    atomic(path, dict(identity=identity, result=result))
    print('Checkpoint complete '+label, flush=True)
    return result


legacy = compile_gvle_h1_native_sum(ibd_spec=fixture['ibd_spec'], nue_spec=fixture['nue_spec'],
    numerics=Numerics(fixture['inner_order'], 1e-7, 1e-30))
checked = compile_checked_sum(dict(zip(legacy.labels, legacy.components)), required_components=legacy.labels,
    parameter_bindings=dict(zip(legacy.labels, legacy.bindings)), free_parameters=legacy.free_parameters)
p = {key:fixture['ibd_spec']['parameters'][key[1]] if key[0] == 'ibd' else fixture['nue_spec']['parameters'][key[1]] for key in checked.parameter_names}
x = jnp.asarray(fixture['energies'])[:, None]
names = checked.free_parameters
vector = jnp.asarray([p[key] for key in names])
direction = jnp.arange(1., len(names)+1.)/len(names)

def compare(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    np.testing.assert_allclose(a, b, rtol=2e-11, atol=1e-30)
    return dict(bitwise_equal=bool(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()),
                max_absolute_difference=float(np.max(np.abs(a-b))) if a.size else 0.)


def values():
    a = checked.evaluate(p, x)
    b = legacy.evaluate(p, x)
    metrics = {name:compare(actual, expected) for name, actual, expected in zip(a._fields, a, b)}
    metrics['total'] = compare(a.total, b.total)
    native = np.asarray(fixture['native_values'])
    np.testing.assert_allclose(a.values, native, rtol=1e-7, atol=1e-30)
    native_relative = float(np.max(abs(np.asarray(a.values)-native)/np.maximum(abs(native), 1e-30)))
    return dict(metrics=metrics, native_relative=native_relative, values=np.asarray(a.values).tolist(),
        value_status=np.asarray(a.value_status).tolist(), gradient_status=np.asarray(a.gradient_status).tolist(),
        errors=np.asarray(a.errors).tolist(), total=np.asarray(a.total).tolist(),
        evaluation='Python checked/legacy APIs calling already-jitted leaf kernels; no added outer jit')

value_result = checkpoint('values', values)


def outer_jit():
    # This is explicitly the legacy numeric descriptor, without public status
    # checks. Its leaves are already jitted; no eager-execution claim is made.
    def raw(v):
        return legacy.operator.kernel(dict(zip(names, v)), x).reshape(len(legacy.components), -1)
    a = jax.jit(raw)(vector)
    return dict(metrics=compare(a, value_result['values']), values=np.asarray(a).tolist(),
        evaluation='Additional outer jit of legacy combined numeric kernel; bypasses checked status API')

checkpoint('outer-jit-numeric', outer_jit)


def jacobians():
    a = checked.jacobian(p, x)
    b = legacy.jacobian(p, x)
    return dict(metrics=compare(a, b), checked=np.asarray(a).tolist(), legacy=np.asarray(b).tolist())

jac_result = checkpoint('full-jacobian', jacobians)
jac = np.asarray(jac_result['checked'])


def jvps():
    a = checked.jvp(p, x, direction)
    b = legacy.jvp(p, x, direction)
    metrics = [compare(actual, expected) for actual, expected in zip(a, b)]
    compare(a[1], jac@np.asarray(direction))
    basis = []
    for i, d in enumerate(np.eye(len(names))):
        ca = checked.jvp(p, x, d)[1]
        cb = legacy.jvp(p, x, d)[1]
        compare(ca, cb)
        compare(ca, jac[:, i])
        basis.append(np.asarray(ca).tolist())
        print('JVP coordinate '+str(i+1)+'/'+str(len(names))+' checked', flush=True)
    return dict(metrics=metrics, direction=np.asarray(direction).tolist(), directional=np.asarray(a[1]).tolist(),
                coordinate_basis=basis)

checkpoint('jvp', jvps)


def vjps():
    # Every point-basis cotangent exercises all seven selected physics axes.
    # A signed multi-point cotangent additionally guards contraction ordering.
    basis = []
    all_equal = True
    for i, cot in enumerate(np.eye(len(x))):
        ca = checked.vjp(p, x, cot)
        cb = legacy.vjp(p, x, cot)
        metrics = compare(ca[1], cb[1]);all_equal &= metrics['bitwise_equal']
        compare(ca[1], jac[i]);compare(ca[0], value_result['total'])
        basis.append(np.asarray(ca[1]).tolist())
        if (i+1) % 10 == 0 or i+1 == len(x):
            print('VJP point basis '+str(i+1)+'/'+str(len(x))+' checked', flush=True)
    cot = jnp.linspace(-1., 1., len(x))
    a = checked.vjp(p, x, cot);b = legacy.vjp(p, x, cot)
    metrics = compare(a[1], b[1]);compare(a[1], jac.T@np.asarray(cot))
    return dict(all_basis_bitwise_equal=bool(all_equal), point_basis=basis,
                signed_cotangent=np.asarray(cot).tolist(), signed_pullback=np.asarray(a[1]).tolist(), metrics=metrics)

checkpoint('vjp', vjps)
source_hashes = {str(Path(m.__file__).resolve()):sha(m.__file__) for key,m in tuple(sys.modules.items())
                 if key.startswith('genie_diff_scanner') and getattr(m, '__file__', None)}
assert {str(Path(path).relative_to(ROOT)):h for path,h in source_hashes.items()} == fixture['source_sha256']
dyld = ctypes.CDLL(None)
dyld._dyld_image_count.restype = ctypes.c_uint32
dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
dyld._dyld_get_image_name.restype = ctypes.c_char_p
images = [dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
assert not any(forbidden(path) or Path(path).name.startswith(('libGFw', 'libGPh')) for path in images)
native_modules = [key for key in sys.modules if key.split('.')[0] in ('ROOT', 'cppyy', 'genie', 'pyroot', 'lhapdf', 'apfel')]
assert not attempts and not process_events and not native_modules
atomic(OUT/'standalone-receipt.json', dict(identity=identity, source_sha256=source_hashes,
    python_isolated=bool(sys.flags.isolated), environment=dict(os.environ), cwd=str(Path.cwd()), loaded_images=images,
    forbidden_attempts=attempts, process_events=process_events, native_modules=native_modules,
    opened_paths=sorted(reads), forbidden_reads=sorted(path for path in reads if forbidden(path)),
    jax=jax.__version__, x64=jax.config.x64_enabled))
print('Guarded checked sum complete: 59 energies, 7 coordinates, full point-basis VJP', flush=True)
