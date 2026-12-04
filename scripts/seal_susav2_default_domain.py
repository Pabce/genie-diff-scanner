#!/usr/bin/env python3
"""Reconstruct default-domain qualification and bind every accepted native row."""
from pathlib import Path
import argparse,gzip,json,math,hashlib
from susav2_default_domain_archives import node_bytes,INDEX
import numpy as np
from susav2_default_domain_common import ROOT,BASE,read,sha,verify,slot
from direct_native_campaign import digest
from genie_diff_scanner.inventory.native import atomic_json

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=BASE/'seal-v1');args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    pure=BASE/'pilot-v1';nominal=BASE/'fixed-native-v1';native=BASE/'fixed-native-tiered-v1';tier=BASE/'order2-refinement-v1';isolated=BASE/'isolated-v1';tests=BASE/'tests-v1'
    for folder,name in [(pure,'summary.json'),(nominal,'pilot-summary.json'),(native,'fd-summary.json'),(isolated,'summary.json'),(tests,'result.json')]:assert read(folder/name)['passed']
    pi=read(pure/'processing-identity.json');ni=read(native/'processing-identity.json');ii=read(isolated/'processing-identity.json')
    hashes={str(Path(__file__).resolve()):sha(Path(__file__).resolve())}
    def bind(path,expected=None):
        p=str(Path(path).resolve());h=sha(p)
        if expected is not None:assert h==expected,(p,h,expected)
        if p in hashes:assert hashes[p]==h
        hashes[p]=h
    for identity in (pi,ni,ii):
        for key in ('sources','input_files'):
            for path,h in identity.get(key,{}).items():bind(path,h)
    geometry_path=BASE/'guard-measure-v1/result.json';geometry=read(geometry_path);assert geometry['passed']
    bind(geometry_path)
    for path,h in geometry['files'].items():bind(path,h)
    archive_payloads=[];native_requests=[]
    for folder in (nominal,native):
        nid=read(folder/'identity.json')
        for path,h in nid['files'].items():bind(path,h)
        for path,h in nid['configuration_namespace']['files'].items():bind(path,h)
        bind(folder/'identity.json');assert nid['genie_commit']=='b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
        for receipt in sorted((folder/'cache').glob('*.json')):
            r=read(receipt);archive=receipt.with_suffix('.json.gz');bind(receipt);bind(archive,r['output_sha256'])
            assert r['request']['identity']==digest(nid)
            for path,h in r['loaded_image_hashes'].items():
                if path not in hashes:bind(path,h)
                else:assert hashes[path]==h
            archive_payloads.append(json.loads(gzip.decompress(archive.read_bytes())));native_requests.append(r['request'])
    chunks=list(nominal.glob('*/chunk-[0-9][0-9][0-9].json'))+list(native.glob('*/chunk-[0-9][0-9][0-9].json'));node_count=0;maximum_reconstruction=0.;minimum_headroom=1.;unique_nodes={}
    archive_index=read(INDEX);index_before=INDEX.read_bytes();repaired_entries=[]
    with slot('seal observed native rows and arithmetic'):
        for index,path in enumerate(sorted(chunks)):
            r=read(path);assert r['passed'];bind(path)
            if r['nodes_path'] not in archive_index:
                archive_path=Path(r['nodes_path']+'.gz');payload=gzip.decompress(archive_path.read_bytes())
                assert hashlib.sha256(payload).hexdigest()==r['nodes_sha256']
                archive_index[r['nodes_path']]=dict(archive_path=str(archive_path),archive_sha256=sha(archive_path),uncompressed_sha256=r['nodes_sha256'],uncompressed_bytes=len(payload),archive_bytes=archive_path.stat().st_size,record_format='native_endian_float64:q0,q3,guard_weight,native_density')
                repaired_entries.append(r['nodes_path'])
            a=archive_index[r['nodes_path']]
            if 'archive' in r:assert r['archive']==a
            bind(a['archive_path'],a['archive_sha256']);assert a['uncompressed_sha256']==r['nodes_sha256']
            assert not Path(r['nodes_path']).exists(),'Canonical archive retains duplicate raw rows'
            raw=r['raw'];assert raw in archive_payloads,'Exported native vector lacks immutable cached payload'
            for reused_path,reused_hash in r.get('reused_source_chunk',{}).items():bind(reused_path,reused_hash)
            assert any(q['rows']==[r['request']] and q['overrides']==r['overrides'] for q in native_requests)
            h,v=raw
            assert v['status']==0 and v['error_estimate'] is None and v['calls']==r['nodes']==v['selected_nodes']<=.8*v['cap']
            assert v['node_file']==r['nodes_path'] and len(v['outer_edges'])==v['total_panels']+1
            payload=gzip.decompress(Path(a['archive_path']).read_bytes());assert hashlib.sha256(payload).hexdigest()==r['nodes_sha256']
            assert len(payload)==a['uncompressed_bytes'] and Path(a['archive_path']).stat().st_size==a['archive_bytes']
            observed=np.frombuffer(payload,dtype=np.float64).reshape((-1,4));assert len(observed)==r['nodes'] and np.isfinite(observed).all() and np.all(observed[:,2]>0)
            value=math.fsum((observed[:,2]*observed[:,3]).tolist());err=abs(value-r['value'])/max(abs(value),1e-30);assert err<ni['node_reconstruction_gate'];maximum_reconstruction=max(maximum_reconstruction,err);minimum_headroom=min(minimum_headroom,r['headroom'])
            if r['nodes_path'] not in unique_nodes:node_count+=len(observed);unique_nodes[r['nodes_path']]=r['nodes_sha256']
            if index%10==0:print('Default-domain seal independently reconstructed',index+1,'/',len(chunks),'chunks;',node_count,'unique native rows',flush=True)
    if repaired_entries:
        (out/'observed-node-archives.before-reconcile.json').write_bytes(index_before)
        atomic_json(INDEX,archive_index)
    bind(INDEX)
    reconciliation=dict(passed=True,chunks_checked=len(chunks),canonical_files=len(unique_nodes),index_before_sha256=hashlib.sha256(index_before).hexdigest(),index_after_sha256=sha(INDEX),repaired_missing_entries=repaired_entries)
    atomic_json(out/'archive-index-reconciliation.json',reconciliation);bind(out/'archive-index-reconciliation.json')
    def covered_value(folder,order,fixture):
        s=read(folder/'summary.json');pre=read(folder/'preflight.json');plan=pre[1];cp=read(folder/'chunk-plan.json')
        assert pre in archive_payloads and cp['preflight_sha256']==sha(folder/'preflight.json')
        assert s['order']==order and s['passed'] and cp['overrides']==s['overrides']
        cursor=0;values=[]
        for i,(first,count,nodes) in enumerate(cp['chunks']):
            p=folder/f'chunk-{i:03}.json';r=read(p);h,v=r['raw']
            bind(p,s['chunk_hashes'][str(p)])
            assert first==cursor and nodes==sum(plan['panel_nodes'][first:first+count]);cursor+=count
            assert v['first_panel']==first and v['panel_count']==count and v['calls']==nodes
            assert v['outer_edges']==plan['outer_edges'] and v['panel_nodes']==plan['panel_nodes']
            assert r['overrides']==s['overrides'] and r['request'][:5]==[1000180400,11,fixture['profile']['hit_pdg'],1.,order]
            assert h['config']=='SuSAv2' and h['registry']['Model-Config']['value']==1
            assert h['integrator_algorithm']=='genie::MECXSec' and h['integrator_configuration']=='Default'
            assert 'QvalueShifterAlg' not in h['registry'] and v['optional_qshift']==0
            assert v['selected_hit_count']==2*fixture['multiplicity'] and (v['target_z'],v['target_n'])==(18,22)
            for key in fixture['keys']:
                scope='integrator:'+key if key=='NSV-Q3Max' else 'cut:'+key if key=='EM-Q2-min' else 'kf:'+key.rsplit('=',1)[1] if key.startswith('FermiMomentumTable::') else 'model:'+key
                expected=r['overrides'].get(scope,fixture['parameters'][key])
                if key.startswith('FermiMomentumTable::'):assert v['kf_reference' if key.endswith('=1000060120') else 'kf_target']==expected
                elif key=='EM-Q2-min':
                    assert v['applied_q2_cut']==h['em_q2_min']==expected
                    assert h['optional_kinematics_added']==('cut:EM-Q2-min' in r['overrides'])
                    if 'cut:EM-Q2-min' in r['overrides']:assert h['kinematics_registry'][key]['value']==expected
                else:assert (h['integrator_registry'] if key=='NSV-Q3Max' else h['registry'])[key]['value']==expected
            assert v['cosine_lower']==-1 and v['lepton_energy_lower']==fixture['constants']['final_mass']
            assert v['incoming_momentum']==fixture['domain']['incoming_momentum'] and v['guard_energy']==1.
            values.append(r['value'])
        assert cursor==plan['total_panels'] and sum(x[2] for x in cp['chunks'])==plan['planned_total_nodes']==s['nodes']
        value=math.fsum(values);assert value==s['value'] and value>0
        return value
    profiles=[];all_checks=[];order_readbacks=[]
    for name in ('proton','neutron'):
        fixture=read(pure/(name+'-inputs.json'));coarse=read(pure/(name+'-pure-4.json'));fine=read(pure/(name+'-pure-8.json'));keys=fixture['keys'];scales=np.maximum(abs(np.array([fixture['parameters'][k] for k in keys])),.01)
        assert fixture['profile']['target_pdg']==1000180400 and fixture['profile']['probe_pdg']==11 and not fixture['profile']['qvalue_shifter'] and fixture['energy']==1
        assert fixture['parameters']['NSV-Q3Max']==2 and fixture['parameters']['EM-Q2-min']==.02
        assert fine['gradient'][keys.index('NSV-Q3Max')]==0
        vr=abs(coarse['value']-fine['value'])/abs(fine['value']);gr=float(np.max(abs(np.array(coarse['gradient'])-fine['gradient'])*scales)/abs(fine['value']));assert vr<pi['value_gate'] and gr<pi['gradient_gate']
        totals=[]
        for order in (2,4):
            totals.append(covered_value(nominal/f'{name}-nominal-{order}',order,fixture))
        nr=abs(totals[0]-totals[1])/abs(totals[1]);nv=abs(fine['value']-totals[1])/abs(fine['value']);assert max(nr,nv)<ni['value_gate']
        checks=[]
        for col,key in enumerate(keys):
            for fraction in ni['fractions']:
                step=float(scales[col]*fraction);values=[]
                r=read(native/f'{name}-check-{col:02}-{fraction:.0e}.json');order=r['native_order']
                for sign in (-1,1):
                    values.append(covered_value(native/f'{name}-fd-{col:02}-{fraction:.0e}-{sign}-o{order}',order,fixture))
                fd=(values[1]-values[0])/(2*step);error=abs(fd-fine['gradient'][col])*scales[col]/abs(fine['value']);r=read(native/f'{name}-check-{col:02}-{fraction:.0e}.json')
                matched=read(tier/(name+'-pure-2.json'))['gradient'][col] if order==2 else fine['gradient'][col]
                matched_error=abs(fd-matched)*scales[col]/abs(fine['value'])
                assert r['native']==fd and r['scaled_error']==error and r['matched_scaled_error']==matched_error and max(error,matched_error)<ni['fd_gate'] and r['passed']
                actual_rule=read(tier/(name+'-pure-2.json')) if order==2 else coarse
                actual_rule_error=abs(fd-actual_rule['gradient'][col])*scales[col]/abs(fine['value']);assert actual_rule_error<ni['fd_gate']
                order_readbacks.append(dict(name=name,key=key,fraction=fraction,native_order=order,original_check_sha256=sha(native/f'{name}-check-{col:02}-{fraction:.0e}.json'),recorded_matched_pure_order=2 if order==2 else 8,recorded_matched_pure=matched,actual_matched_rule_order=order,actual_matched_rule_pure=actual_rule['gradient'][col],actual_matched_rule_scaled_error=float(actual_rule_error),fine_pure_order=8,fine_scaled_error=float(error)))
                checks.append(r);all_checks.append(r)
        operators=[]
        for mode in ii['modes']:
            r=read(isolated/(name+'-'+mode+'-receipt.json'));p=isolated/(name+'-'+mode+'.json.gz');bind(p,r['output_sha256']);raw=json.loads(gzip.decompress(p.read_bytes()));assert raw['passed'] and raw['isolated'] and not raw['native_modules'] and not raw['forbidden_attempts'] and not raw['reference_reads']
            assert raw['explicit_asset_reads']==[fixture['asset']['path']]
            for path,h in raw['production_source_hashes'].items():
                if path in hashes:assert hashes[path]==h
                else:bind(path,h)
            operators.append(dict(mode=mode,error=raw['scaled_error']))
        bind(fixture['asset']['path'],fixture['asset']['sha256'])
        profiles.append(dict(name=name,value=fine['value'],gradient=fine['gradient'],keys=keys,hit_pdg=fixture['profile']['hit_pdg'],selected_hit_count=fixture['multiplicity']*2,native_species_multiplier=fixture['multiplicity'],value_refinement=vr,gradient_refinement=gr,native_refinement=nr,native_relative=nv,checks=len(checks),max_scaled_fd=max(r['scaled_error'] for r in checks),operators=operators))
    assert profiles[0]['keys']==profiles[1]['keys']
    sum_value=math.fsum(p['value'] for p in profiles);sum_gradient=np.sum([p['gradient'] for p in profiles],axis=0).tolist()
    sum_checks=[]
    fixture=read(pure/'proton-inputs.json')
    assert fixture['parameters']==read(pure/'neutron-inputs.json')['parameters']
    for col,key in enumerate(profiles[0]['keys']):
        for fraction in ni['fractions']:
            required=[r for r in all_checks if r['key']==key and r['fraction']==fraction]
            assert len(required)==2 and {r['name'] for r in required}=={'proton','neutron'}
            native_sum=math.fsum(r['native'] for r in required)
            scale=max(abs(fixture['parameters'][key]),.01)
            error=abs(native_sum-sum_gradient[col])*scale/sum_value;assert error<ni['fd_gate']
            sum_checks.append(dict(key=key,fraction=fraction,native=native_sum,pure=sum_gradient[col],scaled_error=error,native_orders={r['name']:r['native_order'] for r in required}))
    # Source establishes both additive selected EM interaction rows and each
    # child's Z/2 or N/2 factor. The already-per-nucleus terms get no extra Z/N.
    source=ROOT.parent/'genie-dev/src/Physics/QuasiElastic/EventGen/QELInteractionListGenerator.cxx';scaling=ROOT.parent/'genie-dev/src/Physics/QuasiElastic/XSection/SuSAv2QELPXSec.cxx'
    bind(source);bind(scaling)
    assert 'Interaction::QELEM(tgtpdg,kPdgProton,ppdg)' in source.read_text() and 'Interaction::QELEM(tgtpdg,kPdgNeutron,ppdg)' in source.read_text()
    assert 'xsec *= tgt.Z() / 2.' in scaling.read_text() and 'xsec *= tgt.N() / 2.' in scaling.read_text()
    sum_source=ROOT.parent/'genie-dev/src/Framework/EventGen/GEVGDriver.cxx';bind(sum_source)
    assert 'xsec = TMath::Max(0., xsec);' in sum_source.read_text() and 'xsec_sum += xsec;' in sum_source.read_text()
    assert all(p['value']>0 for p in profiles)
    original_failure=BASE/'native-v1/pilot-failure.json';assert 'cap escalation' in read(original_failure)['next_action'];bind(original_failure)
    for p in (BASE/'native-v1/cache').rglob('*'):
        if p.is_file():bind(p)
    # Bind processing/summary/receipt files after all data links were checked.
    for folder in (pure,nominal,native,tier,isolated,tests,BASE/'native-v1',BASE/'observer-v1',BASE/'fixed-observer-v1'):
        for p in folder.rglob('*.json'):
            if p.is_file() and '/cache/' not in str(p):bind(p)
    atomic_json(out/'matched-order-readback.json',dict(passed=True,explanation='Original order4 checks recorded pure8 under matched_pure. Preserve those bytes; explicitly label the actual reference and additionally verify saved pure4. Order2 checks already use matched pure2 and fine pure8.',checks=order_readbacks,maximum_actual_matched_error=max(r['actual_matched_rule_scaled_error'] for r in order_readbacks)))
    bind(out/'matched-order-readback.json')
    result=dict(passed=True,scope='One named SuSAv2 config1 Ar40 electron E1 full/default owning-domain deterministic density projection; explicit positive p/n and their additive per-nucleus sum. No stochastic Integral or tune closure.',units='GeV^-2 per nucleus',energy_GeV=1.,nsv_q3max_GeV=2.,rectangle=dict(Tl_lower=0.,Tl_upper=1.-.0005109989461,cosine_lower=-1.,cosine_upper=1.),nsv_activity='locally inactive because E<Q3Max; two native steps verify exact zero partial; no general moving-rectangle derivative extension',em_cut_identity='nominal .02 native fallback; derivative profiles explicitly insert optional CommonParam/Kinematics and verify actual applied cut',profiles=profiles,per_nucleus_sum=dict(value=sum_value,keys=profiles[0]['keys'],gradient=sum_gradient,required_species=[2212,2112],additional_species_weights=[1.,1.],native_sum_contract='GEVGDriver sums max(0,child); all nominal and perturbed children positive in this certificate, so clamp inactive. No unrestricted signed composition claim.'),coordinate_occurrences=len(all_checks)//2,two_step_checks=len(all_checks),max_scaled_fd=max(r['scaled_error'] for r in all_checks),native_chunks=len(chunks),observed_native_rows=node_count,maximum_node_reconstruction_scaled=maximum_reconstruction,minimum_chunk_headroom=minimum_headroom,canonical_node_archives=archive_index,unique_native_row_files=len(unique_nodes),native_fd_orders={str(order):sum(r['native_order']==order for r in all_checks) for order in (2,4)},files=hashes)
    result['per_nucleus_sum']['two_step_checks']=sum_checks
    result['per_nucleus_sum']['max_scaled_fd']=max(r['scaled_error'] for r in sum_checks)
    result['independent_guard_measure']=geometry['profiles']
    atomic_json(out/'seal.json',result);print('Default-domain seal passed',len(all_checks),'two-step checks;',node_count,'native density rows;',len(hashes),'file identities',flush=True)

if __name__=='__main__':main()
