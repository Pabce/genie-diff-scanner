"""Dedicated source-bound helpers; no mutation of earlier MEC or QE packages."""
from pathlib import Path
import contextlib,fcntl,hashlib,json,threading,time
ROOT=Path(__file__).resolve().parents[1]
GENIE=Path('/Users/pbarham/opt/genie-dev')
BASE=ROOT/'audit/full-port-execution-2026-10-31/susav2-mec-default-domain'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(files):
    for p,h in files.items():
        if sha(p)!=h:raise ValueError('Identity drift: '+str(p))
def sources():
    names=['src/genie_diff_scanner/models/mec_tensor_totals.py','src/genie_diff_scanner/models/mec_general.py','src/genie_diff_scanner/models/mec_controls.py','src/genie_diff_scanner/models/tensor_weak.py','src/genie_diff_scanner/models/qel_susav2_integrals.py','src/genie_diff_scanner/core/susav2.py','src/genie_diff_scanner/core/contracts.py','src/genie_diff_scanner/assets/tensors.py','scripts/susav2_mec_domain_common.py','scripts/pilot_susav2_mec_domain.py']
    return {str(ROOT/n):sha(ROOT/n) for n in names}
@contextlib.contextmanager
def slot(label):
    stop=threading.Event();phase=['waiting for shared compute lock']
    def pulse():
        while not stop.wait(20):print('SuSAv2 MEC full domain:',label,phase[0],'; completed units checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    print('SuSAv2 MEC queued:',label,flush=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX);phase[0]='running'
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN);stop.set();time.sleep(2)
def load_case(case):
    from genie_diff_scanner.models import mec_general as m
    from genie_diff_scanner.models.nuclear_general import Target
    p=case['profile'];profile=m.Profile(Target(40,18),11,p['table_name'],p['kf_target_pdg'],p['kf_reference_pdg'])
    return profile,m.load_tensor(case['asset']['path'],profile,expected_sha256=case['asset']['sha256'])
def function(case,order):
    import jax.numpy as jnp
    from genie_diff_scanner.models import mec_tensor_totals as m
    from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
    profile,asset=load_case(case);keys=case['keys'];rule=gauss_legendre(order)
    def fn(x):return m.integral(asset.tensor,profile,dict(zip(keys,x)),case['energy'],rule,**case['constants'])
    return fn,jnp.asarray([case['parameters'][k] for k in keys])
def override_key(key):
    if key=='NSV-Q3Max':return 'integrator:'+key
    if key=='EM-Q2-min':return 'cut:'+key
    if key.startswith('FermiMomentumTable::'):return 'kf:'+key.split('=')[-1]
    return 'model:'+key
