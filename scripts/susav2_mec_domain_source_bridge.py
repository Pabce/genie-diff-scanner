"""Exact one-branch source bridge; allows reuse only for saved valid-tensor work."""
from pathlib import Path
from susav2_mec_domain_common import BASE,read,sha
BRIDGE=BASE/'failure-status-source-bridge-v1/bridge.json'
def validated_bridge():
    b=read(BRIDGE);old=Path(b['original_snapshot']);current=Path(b['source_path'])
    assert b['passed_source_review'] and b['root_requested'] and b['valid_branch_unchanged']
    assert sha(old)==b['original_sha256'] and sha(current)==b['current_sha256']
    before=old.read_text();after=current.read_text()
    assert before.count(b['old_text'])==1 and before.replace(b['old_text'],b['new_text'])==after
    # The entire valid-asset computation is byte-identical.
    marker='    valid&=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for t in assets for x in t]))'
    assert before[before.index(marker):]==after[after.index(marker):]
    return b
def verify(files):
    b=None
    for p,h in files.items():
        actual=sha(p)
        if actual==h:continue
        b=b or validated_bridge()
        if str(Path(p).resolve())!=b['source_path'] or h!=b['original_sha256'] or actual!=b['current_sha256']:
            raise ValueError('Unbridged source/input drift: '+str(p))
