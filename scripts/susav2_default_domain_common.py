"""Source-bound helpers for the new full/default-domain SuSAv2 audit only."""
from pathlib import Path
import contextlib, fcntl, hashlib, json, threading, time

ROOT = Path(__file__).resolve().parents[1]
GENIE = Path('/Users/pbarham/opt/genie-dev')
BASE = ROOT/'audit/full-port-execution-2026-10-31/susav2-default-domain'

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def source_identity():
    paths = sorted((ROOT/'src/genie_diff_scanner').rglob('*.py'))
    paths += [Path(__file__), ROOT/'scripts/pilot_susav2_default_domain.py']
    return {str(p):sha(p) for p in paths}

def verify(files):
    for p,h in files.items():
        if sha(p)!=h:
            raise ValueError('Source/input identity changed: '+str(p))

@contextlib.contextmanager
def slot(label):
    stop = threading.Event()
    phase = ['waiting for shared compute lock']
    def pulse():
        while not stop.wait(20):
            print('SuSAv2 default domain:',label,phase[0],'; completed units are checkpointed',flush=True)
    thread = threading.Thread(target=pulse, daemon=True); thread.start()
    print('SuSAv2 default domain queued:',label,flush=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        phase[0]='running'
        try:
            yield
        finally:
            fcntl.flock(stream,fcntl.LOCK_UN)
            stop.set();time.sleep(2)

def load_case(fixture):
    import jax
    jax.config.update('jax_enable_x64',True)
    from genie_diff_scanner.models import qel_susav2_general as point
    from genie_diff_scanner.models.nuclear_general import Target
    p=fixture['profile']
    profile=point.Profile(Target(40,18),11,p['hit_pdg'],p['table_name'],p['kf_target_pdg'],p['kf_reference_pdg'])
    asset=point.load_tensor(fixture['asset']['path'],profile,expected_sha256=fixture['asset']['sha256'],policy=fixture['asset']['policy'])
    return profile,asset

def function(fixture,order):
    import jax.numpy as jnp
    from genie_diff_scanner.models import qel_tensor_totals as model
    from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
    profile,asset=load_case(fixture); keys=fixture['keys']; rule=gauss_legendre(order)
    def fn(x):
        return model.integral(asset.tensor,profile,dict(zip(keys,x)),fixture['energy'],rule,**fixture['constants'])
    return fn,jnp.asarray([fixture['parameters'][k] for k in keys])
