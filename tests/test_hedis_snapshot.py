"""A portable HEDIS snapshot binds its axes to all constructor coordinates."""
from dataclasses import replace
import hashlib
import json
import jax
import numpy as np
import pytest
from genie_diff_scanner.assets.manifest import AssetManifest,AssetRecord,ConstructionInput,AssetConstructionChanged
from genie_diff_scanner.assets.hedis_snapshot import CONSTRUCTION_KEYS,CONSUMER,load_table


def bundle(tmp_path):
    values={k:1. for k in CONSTRUCTION_KEYS}
    values.update({'LHAPDF-set':'synthetic','LHAPDF-member':0,'Is-NLO':False,'Scheme':'CSMS',
                   'Quark-Threshold':0,'NGridX':2,'NGridQ2':2,'MassW':80.,'MassZ':91.,'Rho':0.})
    inputs=tuple(ConstructionInput.from_value(CONSUMER,k,values[k]) for k in sorted(values))
    metadata={'role':'diagnostic','serialization':'native_text6','x_knots':[.1,.5],'q2_knots':[1.,4.],
              'constructor_inputs':[{'consumer':p.consumer,'key':p.key,'value':json.loads(p.value_json)} for p in inputs]}
    payloads={'construction':json.dumps(metadata).encode(),'channel':b'1 2 3 4 11 12 13 14 21 22 23 24'}
    records=[]
    for name,payload in payloads.items():
        (tmp_path/name).write_bytes(payload)
        records.append(AssetRecord(name,'bundle',name,hashlib.sha256(payload).hexdigest(),len(payload),
            'diagnostic','test-only','exact','synthetic loader diagnostic',inputs))
    return AssetManifest(tuple(records)),{(CONSUMER,k):v for k,v in values.items()},metadata


def test_verified_axes_and_constructor_guards(tmp_path):
    jax.config.update('jax_enable_x64',True)
    manifest,state,_=bundle(tmp_path)
    roots={'bundle':tmp_path}
    with pytest.raises(ValueError,match='Diagnostic'):
        load_table(manifest,'channel',roots,construction_state=state)
    result=load_table(manifest,'channel',roots,construction_state=state,allow_diagnostic=True)
    np.testing.assert_array_equal(result.x,[.1,.5])
    np.testing.assert_array_equal(result.values[0,1,1],[4,14,24])
    with pytest.raises(AssetConstructionChanged,match='Live asset construction'):
        load_table(manifest,'channel',roots,construction_state=state,
                   varied_parameters=[(CONSUMER,'MassW')],allow_diagnostic=True)
    with pytest.raises(AssetConstructionChanged):
        load_table(manifest,'channel',roots,construction_state={**state,(CONSUMER,'MassW'):81.},allow_diagnostic=True)


def test_metadata_and_table_cannot_silently_disagree(tmp_path):
    jax.config.update('jax_enable_x64',True)
    manifest,state,metadata=bundle(tmp_path)
    metadata['constructor_inputs'][0]['value']='changed'
    payload=json.dumps(metadata).encode();(tmp_path/'construction').write_bytes(payload)
    changed=replace(manifest.records[0],sha256=hashlib.sha256(payload).hexdigest(),size_bytes=len(payload))
    manifest=AssetManifest((changed,manifest.records[1]))
    with pytest.raises(ValueError,match='identity mismatch'):
        load_table(manifest,'channel',{'bundle':tmp_path},construction_state=state,allow_diagnostic=True)


def test_modified_construction_axes_fail_byte_identity(tmp_path):
    jax.config.update('jax_enable_x64',True)
    manifest,state,metadata=bundle(tmp_path)
    metadata['x_knots']=[.2,.8]
    (tmp_path/'construction').write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='identity mismatch'):
        load_table(manifest,'channel',{'bundle':tmp_path},construction_state=state,allow_diagnostic=True)


def test_axes_count_must_match_declared_constructor_state(tmp_path):
    jax.config.update('jax_enable_x64',True)
    manifest,state,metadata=bundle(tmp_path)
    state[(CONSUMER,'NGridX')]=400
    for item in metadata['constructor_inputs']:
        if item['key']=='NGridX':item['value']=400
    inputs=tuple(ConstructionInput.from_value(p['consumer'],p['key'],p['value']) for p in metadata['constructor_inputs'])
    payload=json.dumps(metadata).encode();(tmp_path/'construction').write_bytes(payload)
    records=[replace(r,construction_inputs=inputs) for r in manifest.records]
    records[0]=replace(records[0],sha256=hashlib.sha256(payload).hexdigest(),size_bytes=len(payload))
    with pytest.raises(ValueError,match='axis count'):
        load_table(AssetManifest(tuple(records)),'channel',{'bundle':tmp_path},construction_state=state,allow_diagnostic=True)
