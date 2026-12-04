"""Independent NumPy-only reconstruction of canonical component-flux evidence.

Never imports production kernels or trusts cached coordinate error scalars.
Both component rows are independently scaled before any inclusive-total check.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def review(out):
    summary=read(out/'summary.json');fixture=read(out/'fixture.json');nominal=read(out/'nominal.json');gates=read(out/'predeclared-gates.json')
    assert gates==dict(native_relative=1e-7,value_refinement_relative=2e-8,full_Jacobian_refinement_over_component_nominal=2e-6,
        native_FD_over_component_nominal=3e-6,operator_relative=2e-11,absolute=1e-30)
    identity=read(out/'native/identity.json');processing=read(out/'processing-identity.json')
    assert identity['genie_commit']=='b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
    assert summary['native_identity']==digest(identity) and summary['processing_identity']==digest(processing)
    for p,h in processing.items():assert sha(ROOT/p)==h,p
    for p,h in identity['files'].items():assert sha(p)==h,p
    for p,h in identity['configuration_namespace']['files'].items():assert sha(p)==h,p
    assert {str(p.resolve()) for directory in identity['configuration_namespace']['roots'] for p in Path(directory).glob('*.xml') if p.is_file()}==set(identity['configuration_namespace']['files'])
    assert fixture['processing_identity']==digest(processing)
    # Fresh v3 pure/operator science is tied only to its current source. The
    # prior source histories are checked solely to trace canonical native reuse.
    checkpoint_identities={digest(processing)}
    historical=out.parent/'validation-v2'
    migration=read(out/'native-reuse-source-bridge.json');historical_processing=read(historical/'processing-identity.json')
    changed='src/genie_diff_scanner/observables/component_flux_mixture.py'
    assert migration['changed_files']==[changed] and migration['from_processing_identity']==digest(historical_processing)
    assert migration['to_processing_identity']==digest(processing)
    assert {k:v for k,v in historical_processing.items() if k!=changed}=={k:v for k,v in processing.items() if k!=changed}
    archived=historical/migration['archived_prior_source']
    assert sha(archived)==historical_processing[changed]==migration['archived_prior_source_sha256']
    assert migration['native_identity_sha256']==sha(out/'native/identity.json')
    for name,h in migration['canonical_native_receipts'].items():assert sha(out/'native/cache'/name)==h
    old=read(historical/'processing-identity-before-bookkeeping-repair.json');bridge=read(historical/'bookkeeping-repair-bridge.json')
    assert bridge['from_processing_identity']==digest(old) and bridge['to_processing_identity']==digest(historical_processing)
    assert bridge['changed_files']==['scripts/validate_component_flux_mixture.py']
    assert {k:v for k,v in old.items() if k!=bridge['changed_files'][0]}=={k:v for k,v in historical_processing.items() if k!=bridge['changed_files'][0]}
    assert sha(historical/'validator-before-bookkeeping-repair.py')==old[bridge['changed_files'][0]]
    for name,h in bridge.get('additional_checkpoint_processing_manifests',{}).items():
        previous=read(historical/name);assert digest(previous)==h
        assert {k:v for k,v in previous.items() if k!=bridge['changed_files'][0]}=={k:v for k,v in historical_processing.items() if k!=bridge['changed_files'][0]}
    for name,h in bridge.get('additional_archived_coordinator_sources',{}).items():assert sha(historical/name)==h
    assert nominal['processing_identity'] in checkpoint_identities
    initial=out.parent/'validation-v1';relocation=read(initial/'superseded-source.json');initial_processing=read(initial/'processing-identity.json')
    assert sha(initial/relocation['archived_prior_source'])==initial_processing[changed]==relocation['previous_source_sha256']
    assert old[changed]==relocation['selected_source_sha256']==historical_processing[changed]
    assert {k:v for k,v in initial_processing.items() if k!=changed}=={k:v for k,v in old.items() if k!=changed}
    assert relocation['canonical_native_identity_sha256']==sha(out/'native/identity.json')
    for name,h in relocation['canonical_native_receipts_at_relocation'].items():assert sha(out/'native/cache'/name)==h
    knots=np.array([.005,.02,.08]);heights=np.array([1.,2.,.5]);abundance=3.
    assert fixture['knots']==knots.tolist() and fixture['heights']==heights.tolist() and fixture['abundance']==abundance
    grids={};energies=list(knots);offset=3
    for order in (4,8,16):
        z,w=np.polynomial.legendre.leggauss(order);panels=[]
        for i,(low,high) in enumerate(zip(knots[:-1],knots[1:])):
            e=(low+high)/2+(high-low)*z/2;q=(high-low)*w/2
            hats=np.zeros((3,len(e)));hats[i]=(high-e)/(high-low);hats[i+1]=(e-low)/(high-low)
            panels.append((e,q,hats))
        e=np.concatenate([p[0] for p in panels]);q=np.concatenate([p[1] for p in panels]);hats=np.concatenate([p[2] for p in panels],axis=1)
        grids[order]=(slice(offset,offset+len(e)),q,hats);offset+=len(e);energies.extend(e)
    saved_nodes=read(out/'nodes.json')
    for order,(sl,q,hats) in grids.items():
        np.testing.assert_array_equal(saved_nodes[str(order)]['energy'],energies[sl])
        np.testing.assert_array_equal(saved_nodes[str(order)]['quadrature'],q)
        np.testing.assert_allclose(saved_nodes[str(order)]['hats'],hats,rtol=2e-14,atol=2e-16)
    areas=np.array([.5*(knots[1]-knots[0]),.5*(knots[2]-knots[0]),.5*(knots[2]-knots[1])]);flux_area=areas@heights
    vectors={};receipts={};metadata=None;native_component_max=0.
    cache=out/'native/cache'
    for rp in sorted(cache.glob('*.json')):
        receipt=read(rp);request=receipt['request'];assert request['identity']==digest(identity) and request['model']=='GVLE'
        np.testing.assert_array_equal(np.array(request['rows'])[:,0],energies)
        archive=rp.with_suffix('.json.gz');assert sha(archive)==receipt['output_sha256']
        for p,h in receipt['loaded_image_hashes'].items():assert sha(p)==h,p
        rows=json.loads(gzip.decompress(archive.read_bytes()));meta=rows[0]
        assert meta['tune']=='GVLE18_01a_00_000' and meta['generator_list']=='Default' and meta['target']==1000010010 and meta['probe']==-12
        assert [r['algorithm'] for r in meta['interactions']]==['genie::IBDXSecMap/Default','genie::NuElectronPXSec/Default']
        assert all(r['valid_process'] for r in meta['interactions'])
        key=tuple(sorted(request['overrides'].items()));assert key not in vectors
        raw=np.array([r['components'] for r in rows[1:]]).T;assert raw.shape==(2,len(energies)) and np.isfinite(raw).all()
        values=np.maximum(raw,0.);np.testing.assert_array_equal([r['energy'] for r in rows[1:]],energies)
        np.testing.assert_allclose(values.sum(axis=0),[r['driver_total'] for r in rows[1:]],rtol=2e-14,atol=1e-30)
        np.testing.assert_allclose(values.sum(axis=0),[r['sum_clamped'] for r in rows[1:]],rtol=2e-14,atol=1e-30)
        vectors[key]=values;receipts[key]=meta
        if not key:metadata=meta
    assert len(vectors)==29 and metadata is not None
    assert not list(cache.glob('*-attempt-*')),'Successful duplicate raw attempts should be absent'
    base_regs=metadata['consumers'];sv='genie::StrumiaVissaniIBDPXSec/Default';ne='genie::NuElectronPXSec/Default'
    keys=['ibd:'+k for k in ('CabibboAngle','QEL-FA0','QEL-Ma','QEL-Mv','AnomMagnMoment-P','AnomMagnMoment-N')]+['nue:WeinbergAngle']
    baseline=[]
    for key in keys:
        who,k=key.split(':');baseline.append(base_regs[sv if who=='ibd' else ne][k]['value'])
    for key,meta in receipts.items():
        changed=dict(key)
        assert meta['interactions']==metadata['interactions'] and meta['constants']==metadata['constants'] and meta['pdg_masses']==metadata['pdg_masses']
        for who,registry in base_regs.items():
            consumer='ibd' if who==sv else 'nue' if who==ne else None
            for k,item in registry.items():
                expected=dict(item)
                if consumer and consumer+':'+k in changed:expected['value']=changed[consumer+':'+k]
                assert meta['consumers'][who][k]==expected,(key,who,k)
        assert meta['graph']['edges']==metadata['graph']['edges'] and meta['graph']['interaction_roots']==metadata['graph']['interaction_roots']
        assert [(x['instance'],x['algorithm']) for x in meta['graph']['instances']]==[(x['instance'],x['algorithm']) for x in metadata['graph']['instances']]
    assert fixture['ibd_spec']['parameters']=={k:base_regs[sv][k]['value'] for k in fixture['ibd_spec']['parameters']}
    assert fixture['nue_spec']['parameters']=={'WeinbergAngle':base_regs[ne]['WeinbergAngle']['value']}
    def integrals(values,order,exposure=False):
        sl,q,hats=grids[order];moments=values[:,sl]@(hats*q).T
        result=moments@heights*(abundance if exposure else 1/flux_area)
        return np.r_[result,result.sum()],moments
    fd_metrics=[];case_metrics={}
    for case in ('normalized','exposure'):
        exposure=case=='exposure';row=nominal['cases'][case];actual=np.array(row['orders']['8']['values']);jac=np.array(row['orders']['8']['jacobian']);scale=np.maximum(abs(actual),1e-30)
        expected,moments=integrals(vectors[()],16,exposure)
        np.testing.assert_allclose(actual,expected,rtol=gates['native_relative'],atol=1e-30)
        # Recompute nominal inner/outer refinements from saved raw arrays.
        for order in (4,8,16):
            checkpoint=read(out/f'{case}-outer-{order}.json');assert checkpoint['processing_identity'] in checkpoint_identities
            np.testing.assert_array_equal(checkpoint['values'],row['orders'][str(order)]['values'])
            np.testing.assert_array_equal(checkpoint['jacobian'],row['orders'][str(order)]['jacobian'])
        finer=row['orders']['16'];ve=float(np.max(abs(actual-np.array(finer['values']))/scale));je=float(np.max(abs(jac-np.array(finer['jacobian']))/scale[:,None]))
        assert ve<2e-8 and je<2e-6
        inner=read(out/f'{case}-inner-128.json');ie=float(np.max(abs(jac-np.array(inner['jacobian']))/scale[:,None]));assert ie<2e-6
        expjac=(abundance*moments if exposure else (moments-expected[:2,None]*areas)/flux_area)
        expjac=np.c_[expjac,expected[:2]/abundance if exposure else np.zeros(2)];expjac=np.r_[expjac,expjac.sum(axis=0,keepdims=True)]
        np.testing.assert_allclose(jac[:,7:],expjac,rtol=2e-10,atol=1e-30)
        if not exposure:np.testing.assert_array_equal(jac[:,-1],0.)
        for i,key in enumerate(keys):
            for factor in (5e-5,1.25e-5):
                step=factor*max(abs(baseline[i]),.1)
                minus=integrals(vectors[((key,baseline[i]-step),)],16,exposure)[0]
                plus=integrals(vectors[((key,baseline[i]+step),)],16,exposure)[0]
                fd=(plus-minus)/(2*step);err=float(np.max(abs(fd-jac[:,i])/scale));assert err<3e-6,(case,key,err)
                coordinate=read(out/f'coordinate-{i}-step-{factor}.json');assert coordinate['processing_identity'] in checkpoint_identities
                cached=coordinate['cases'][case]
                # Cached scalars are checked only after independent recomputation.
                np.testing.assert_allclose(cached['native_minus'],minus,rtol=3e-14,atol=1e-30)
                np.testing.assert_allclose(cached['native_plus'],plus,rtol=3e-14,atol=1e-30)
                np.testing.assert_allclose(cached['native_fd'],fd,rtol=1e-7,atol=1e-27)
                fd_metrics.append(dict(case=case,key=key,step=step,error_over_component_nominal=err))
        case_metrics[case]=dict(native_relative=float(np.max(abs(actual-expected)/scale)),outer_value_relative=ve,outer_Jacobian_over_component_nominal=je,inner_Jacobian_over_component_nominal=ie)
    operator_metrics={}
    for mode in ('eager','jit','full_jacobian','jvp','vjp'):
        path=out/f'isolated-{mode}.json';receipt=read(out/f'isolated-{mode}-receipt.json');saved=read(path)
        assert receipt['returncode']==0 and receipt['output_sha256']==sha(path)
        assert receipt['request']['processing_identity']==digest(processing) and receipt['request']['fixture_sha256']==sha(out/'fixture.json')
        assert saved['worker_sha256']==sha(ROOT/'scripts/component_flux_mixture_worker.py') and saved['fixture_sha256']==sha(out/'fixture.json')
        assert saved['python_isolated'] and saved['x64'] and saved['cwd']==saved['environment']['HOME']
        assert not saved['forbidden_attempts'] and not saved['forbidden_reads'] and not saved['process_events'] and not saved['native_modules']
        assert not any('/genie-dev/' in p or '/Cellar/root/' in p or Path(p).name.startswith(('libGFw','libGPh')) for p in saved['loaded_images'])
        for p in saved['opened_paths']:
            if '/audit/' in p:assert p in (str(out/'fixture.json'),str(path))
            assert '/genie-dev/' not in p and '/reference/' not in p
        assert {str(Path(p).relative_to(ROOT)):h for p,h in saved['production_closure'].items()}==fixture['processing_sources']
        for p,h in saved['production_closure'].items():assert sha(p)==h
        for case,row in saved['cases'].items():
            expected=nominal['cases'][case]['orders']['8'];jac=np.array(expected['jacobian'])
            np.testing.assert_allclose(row['values'],expected['values'],rtol=2e-11,atol=1e-30)
            np.testing.assert_allclose(row['jacobian'],jac,rtol=2e-11,atol=1e-30)
            assert row['units']==nominal['cases'][case]['measure']['units'] and row['normalization']==nominal['cases'][case]['measure']['normalization']
            if case=='normalized':np.testing.assert_array_equal(np.asarray(row['jacobian'])[:,-1],0.)
            if mode=='jvp':np.testing.assert_allclose(row['directional'],jac@fixture['direction'],rtol=2e-11,atol=1e-30)
        operator_metrics[mode]=dict(sha256=sha(path),component_rows=2,total_rows=1,coordinates=11)
    tests=read(out.parent/'targeted-tests-v3.json');assert tests['returncode']==0
    assert tests['log_sha256']==sha(out.parent/'targeted-tests-v3.log') and tests['source_sha256']==processing['src/genie_diff_scanner/observables/component_flux_mixture.py']
    for path,h in tests['tests'].items():assert sha(ROOT/path)==h
    end=read(out/'end-identity-check.json');assert end==dict(passed=True,native_identity=digest(identity),processing_identity=digest(processing))
    result=dict(passed=True,independent_numpy_reconstruction=True,production_kernels_imported=False,native_configurations=29,native_rows_per_configuration=len(energies),
        native_FD_checks_reconstructed=28,component_scales_preserved=True,max_FD_over_component_nominal=max(r['error_over_component_nominal'] for r in fd_metrics),
        cases=case_metrics,FD_checks=fd_metrics,operators=operator_metrics,full_tune_qualified=False,
        native_identity=digest(identity),processing_identity=digest(processing),reviewer_sha256=sha(__file__),summary_sha256=sha(out/'summary.json'))
    (out/'saved-evidence-reconstruction.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('FD_checks','operators')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);review(p.parse_args().output.resolve())
