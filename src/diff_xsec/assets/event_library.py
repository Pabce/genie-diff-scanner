"""Strict portable export of native EvtLib total graphs; no ROOT dependency."""
from pathlib import Path
import hashlib,json,math,re
import jax.numpy as jnp
from ..numerics.root_graph import Graph


def load(path,*,expected_sha256):
    blob=Path(path).read_bytes()
    if not re.fullmatch('[0-9a-f]{64}',expected_sha256) or hashlib.sha256(blob).hexdigest()!=expected_sha256:raise ValueError('Portable event-library identity mismatch')
    raw=json.loads(blob)
    if set(raw)!={'schema_version','native_asset_sha256','root_version','graphs'} or raw['schema_version']!=1 or not re.fullmatch('[0-9a-f]{64}',raw['native_asset_sha256']):raise ValueError('Malformed event-library provenance')
    if raw['root_version']!='6.40.00':raise NotImplementedError('Pinned ROOT6.40 graph semantics required')
    if not isinstance(raw['graphs'],list):raise ValueError('Graph list required')
    graphs={}
    for row in raw['graphs']:
        if set(row)!={'target_pdg','probe_pdg','current','sorted_x','x','y'}:raise ValueError('Malformed graph schema')
        t,p,c=row['target_pdg'],row['probe_pdg'],row['current'];x,y=row['x'],row['y']
        if type(t)is not int or not t or type(p)is not int or p not in (-16,-14,-12,12,14,16) or c not in ('CC','NC') or (c=='NC'and abs(p)!=14) or type(row['sorted_x'])is not bool:raise ValueError('Invalid native graph key/selector')
        if not isinstance(x,list) or not isinstance(y,list) or len(x)!=len(y) or any(type(v) not in (int,float) or not math.isfinite(v) for v in x+y):raise ValueError('Malformed graph arrays')
        if row['sorted_x'] and any(b<a for a,b in zip(x,x[1:])):raise ValueError('False sorted-X bit; automatic repair is prohibited')
        key=(t,p,c)
        if key in graphs:raise ValueError('Duplicate graph identity')
        graphs[key]=Graph(jnp.asarray(x,dtype=jnp.float64),jnp.asarray(y,dtype=jnp.float64),row['sorted_x'])
    return graphs,raw
