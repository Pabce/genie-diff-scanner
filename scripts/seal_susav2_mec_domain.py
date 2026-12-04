#!/usr/bin/env python3
"""Freeze a selected source/artifact candidate for independent root review."""
from pathlib import Path
import gzip,hashlib
from susav2_mec_domain_common import ROOT,GENIE,BASE,read,sha,slot,sources
from susav2_mec_domain_source_bridge import verify,validated_bridge,BRIDGE
from genie_diff_scanner.inventory.native import atomic_json

def main():
    bridge=validated_bridge()
    failed=read(BASE/'pure-v1/summary.json');assert not failed['passed']
    for name in ('pure-v2','pure-v3'):
        assert read(BASE/name/'summary.json')['passed'];r=read(BASE/name/'processing-identity.json');verify(r['sources'])
    for name in ('native-v1','native-gauss3-v1'):
        assert read(BASE/name/'pilot-summary.json')['passed'];r=read(BASE/name/'processing-identity.json');verify(r['sources']);verify(r['input_files'])
    fd=read(BASE/'native-gauss3-fd-v1/fd-summary.json');assert fd['passed'] and fd['checks']==14 and fd['coordinate_occurrences']==7
    r=read(BASE/'native-gauss3-fd-v1/processing-identity.json');verify(r['sources']);verify(r['input_files'])
    tests=read(BASE/'tests-v2/result.json');assert tests['passed']
    assert tests['source_sha256']==sha(ROOT/'tests/test_mec_tensor_totals.py')
    isolated=read(BASE/'isolated-v1/summary.json');assert isolated['passed'] and isolated['modes']==5
    for path in (BASE/'isolated-v1').glob('*-receipt.json'):
        r=read(path);verify(r['sources']);result=path.with_name(path.name.replace('-receipt.json','.json.gz'))
        assert sha(result)==r['output_sha256'];raw=__import__('json').loads(gzip.decompress(result.read_bytes()));assert raw['passed'];verify(raw['production_source_hashes'])
    measure=read(BASE/'guard-measure-v1/result.json');assert measure['passed'] and {r['order'] for r in measure['profiles']}=={2,3,4};verify(measure['files'])
    density=read(BASE/'saved-density-review-v1/result.json');assert density['passed'] and density['native_density_calls']==0;verify(density['files'])
    registries=read(BASE/'saved-registry-review-v1/result.json');assert registries['passed'] and registries['native_density_calls']==0;verify(registries['files'])
    # Both source bridges preserve exactly the valid scientific computation.
    observer_bridge=read(BASE/'observer-gauss3-v1/source-bridge.json');verify(observer_bridge['original']);verify(observer_bridge['extended'])
    original=Path(next(iter(observer_bridge['original']))).read_text();extended=Path(next(iter(observer_bridge['extended']))).read_text()
    expected=original.replace('(order!=2&&order!=4)','(order!=2&&order!=3&&order!=4)').replace('  else{nodes={.06943184420297371239','  else if(order==3){nodes={.11270166537925831148,.5,.88729833462074168852};weights={.27777777777777777778,.44444444444444444444,.27777777777777777778};}\n  else{nodes={.06943184420297371239')
    assert extended==expected
    out=BASE/'frozen-v1';out.mkdir(exist_ok=True)
    names=['src/genie_diff_scanner/models/mec_tensor_totals.py','docs/dev/SUSAV2_MEC_DEFAULT_DOMAIN.md','tests/test_mec_tensor_totals.py']
    names += ['reference/susav2_mec_default_domain.cxx','reference/susav2_mec_default_domain_gauss3.cxx']
    names += [str(p.relative_to(ROOT)) for p in (ROOT/'scripts').glob('*susav2_mec_domain*.py')]
    selected_sources={str(ROOT/n):sha(ROOT/n) for n in sorted(set(names))}
    artifacts=[p for p in sorted(BASE.rglob('*')) if p.is_file() and out not in p.parents and p.name!='completion-controller.json']
    with slot('freeze MEC full-domain source/artifact candidate'):
        artifact_hashes={str(p):sha(p) for p in artifacts}
        atomic_json(out/'artifact-manifest.json',dict(files=artifact_hashes,count=len(artifact_hashes),bytes=sum(p.stat().st_size for p in artifacts)))
        atomic_json(out/'source-manifest.json',dict(files=selected_sources,selected_valid_science_sources=sources(),failure_status_bridge_sha256=sha(BRIDGE)))
        result=dict(state='frozen_candidate_for_root_review',passed=True,scope='direct configured original-asset SuSAv2 MEC EM Ar40 electron E1 full default MECXSec outgoing rectangle; one inclusive interaction; no stochastic owning Integral/full tune claim',raw_gradient_status='UNQUALIFIED',value=read(BASE/'pure-v3/pure-8.json')['value'],controls=read(BASE/'pure-v3/inputs.json')['keys'],native_fd_checks=14,coordinate_occurrences=7,fd_max_scaled_error=fd['max_scaled_error'],pure3_refinement=read(BASE/'pure-v3/summary.json'),native_nominal3=read(BASE/'native-gauss3-v1/pilot-summary.json')['profiles'][0],isolated_max_scaled_error=isolated['maximum_scaled_error'],saved_density_sampled_rows=density['rows'],saved_density_max_scaled_error=density['max_scaled_error'],guard_area_max_relative=measure['max_relative_error'],native_checkout='b230cbdd6b35bedcd0725cd0962a9ff57d58d695',sources_sha256=sha(out/'source-manifest.json'),artifacts_sha256=sha(out/'artifact-manifest.json'),failure_status_source_bridge=bridge)
        atomic_json(out/'qualification.json',result)
        (out/'selected-source-paths.txt').write_text(''.join(str(Path(p).relative_to(ROOT))+'\n' for p in selected_sources))
        print('Frozen MEC full-domain candidate',result,flush=True)
if __name__=='__main__':main()
