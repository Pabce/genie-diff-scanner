#!/usr/bin/env python3
"""Exact saved-vector bridge to the compact KNO density exporter."""
import fcntl,gzip,json,threading
from pathlib import Path
import numpy as np
from validate_kno_cached import ROOT,GENIE,source_files
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
BASE=ROOT/'audit/full-port-execution-2026-10-31/dis-general'


def main():
    out=BASE/'kno-density-batch-bridge-v1'
    paths=[p for p in source_files() if p.name not in ('kno_cached.cxx','kno_cached-build-command.json')]
    paths += [ROOT/'reference/kno_density_batch.cxx',ROOT/'out/reference/kno_density_batch-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/kno_density_batch',paths,genie=GENIE,
        native_profile='compact_cached_or_uncached_KNO; explicit_model_selector_and_input_flags; no_total')
    checks=[]
    for name,model in [('kno-pilot-v1','KNO'),('kno-cached-pilot-v1','KNO-CACHED')]:
        source=BASE/name
        for receipt in sorted((source/'cache').glob('*.json')):
            saved=json.loads(receipt.read_text());payload=receipt.with_suffix('.json.gz');assert sha(payload)==saved['output_sha256']
            previous=json.loads(gzip.decompress(payload.read_bytes()));request=saved['request']
            result=native(model,request['rows'],request['overrides'])
            actual=np.array([r['value'] for r in result[1:]]);expected=np.array([r['value'] for r in previous[1:]])
            np.testing.assert_array_equal(actual,expected)
            a,b=dict(result[0]),dict(previous[0]);a.pop('adapter_profile');b.pop('adapter_profile')
            ai=a.pop('loaded_images');bi=b.pop('loaded_images')
            assert ai[1:]==bi[1:] and a==b,'Metadata/library closure differs beyond adapter self identity'
            record=dict(source_receipt=str(receipt.relative_to(ROOT)),source_receipt_sha256=sha(receipt),old_native_identity=request['identity'],
                profile=model,points=len(actual),bit_exact=True);checks.append(record);atomic_json(out/'progress.json',checks)
            print('Compact KNO exact bridge '+model+' '+str(len(actual))+' points',flush=True)
    atomic_json(out/'summary.json',dict(passed=True,checks=checks,total_points=sum(c['points'] for c in checks),
        native_identity=native.identity_hash,new_binary_sha256=sha(ROOT/'out/reference/kno_density_batch'),
        sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'reference/kno_density_batch.cxx')},
        scope='Exact saved native values and metadata closure; no new physics qualification'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('Compact KNO bridge waiting/running; native vectors checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('Compact KNO bridge waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
    finally:stop.set()
