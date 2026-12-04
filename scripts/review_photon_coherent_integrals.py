#!/usr/bin/env python3
"""Independent saved-vector/weight/operator reconstruction for a bounded profile.

This is the campaign author's readback; its result is an acceptance candidate,
not a claim that a separate reviewer has approved it.
"""
import argparse,gzip,json,math
from pathlib import Path
import numpy as np
from validate_photon_coherent_integrals import independent_rule,slot
from direct_native_campaign import sha,digest,configuration_snapshot
from genie_diff_scanner.inventory.native import atomic_json,verify_nominal_xml_precedence
from genie_diff_scanner.models import photon_coherent as density
from genie_diff_scanner.models.high_energy_born import Constants as BornConstants
from genie_diff_scanner.core import Target
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/photon-coherent-integrals'
read=lambda p:json.loads(Path(p).read_text())

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    pure=BASE/'positive-invariant-pure-v2';native=BASE/'native-qualification-v3';isolated=BASE/'isolated-v1'
    candidate=read(pure/'candidate.json');assert candidate['passed'] and candidate['combined_value']<2e-7 and candidate['combined_jacobian']<3e-6
    assert len(candidate['checks'])==3 and all(c['value']<2e-7 and c['jacobian']<3e-6 for c in candidate['checks'])
    pidentity=read(pure/'identity.json');nidentity=read(native/'identity.json');bridge=read(native/'validator-only-source-receipt-bridge.json');validator=str(ROOT/'scripts/validate_photon_coherent_integrals.py')
    assert bridge['passed'] and bridge['science_gates_unchanged'] and set(bridge['changed_source'])=={validator}
    for p,h in pidentity.items():
        if sha(p)!=h:assert p==validator and h==bridge['changed_source'][p]['old'] and sha(p)==bridge['changed_source'][p]['new']
    assert all(sha(p)==h for p,h in nidentity.items())
    for item in (candidate['coarse'],candidate['fine']):
        arr=pure/('order-'+'-'.join(map(str,item['order']))+'.npz');assert sha(arr)==item['sha256'];x=np.load(arr);assert float(x['value'])==item['value'] and float(x['jacobian'])==item['jacobian']
    config=read(native/'config.json');order=tuple(config['orders'][0]);assert list(order)==candidate['coarse']['order'] and config['profile']=='full' and config['map_version']=='positive-invariant-v1' and config['threshold_map'] and config['native_fd']
    summary=read(native/'summary.json');report=summary['orders'][0];arr=native/('order-'+'-'.join(map(str,order))+'.npz');assert sha(arr)==report['sha256'];x=np.load(arr);value=float(x['value'][0]);jac=float(x['jacobian'][0,0]);assert value==candidate['coarse']['value'] and jac==candidate['coarse']['jacobian']
    runtime=read(native/'native/identity.json');assert all(sha(p)==h for p,h in runtime['files'].items());assert configuration_snapshot(runtime['genie'],runtime['tune'])==runtime['configuration_namespace']
    cache=native/'native/cache';receipts={p.stem:read(p) for p in cache.glob('*.json')};assert len(receipts)==9
    loaded={};rows=0
    for key,r in receipts.items():
        assert key==digest(r['request']) and r['request']['identity']==digest(runtime)
        assert sha(cache/(key+'.json.gz'))==r['output_sha256'];assert all(sha(p)==h for p,h in r['loaded_image_hashes'].items());loaded.update(r['loaded_image_hashes']);rows+=len(r['request']['rows'])
    meta=read(ROOT/'audit/full-port-execution-2026-10-31/photon-coherent/pilot-v1/inputs.json');c=density.Constants(BornConstants(*meta['born_constants']),*meta['other_constants']);target=Target(1000060120,12,6);bounds=np.asarray(config['bounds']);panels=tuple(map(tuple,config['panels']))
    checks=[];vectors=[]
    def reconstruct(loge):
        energy=1e5*np.exp(loge);points,w=independent_rule(bounds,order,energy=energy,target=target,constants=c,rule=config['rule'],panels=panels,threshold_map=True)
        rr=[[target.pdg,14,float(energy),*map(float,p),0] for p in points];request=dict(identity=digest(runtime),model='Default',rows=rr,overrides={});key=digest(request);r=receipts[key];assert r['request']==request
        raw=json.loads(gzip.decompress((cache/(key+'.json.gz')).read_bytes()));assert len(raw)==len(rr)+1;verify_nominal_xml_precedence(runtime['genie'],runtime['tune'],raw[0]['resolved_xml']);assert raw[0]['born_constants']==meta['born_constants'] and raw[0]['other_constants']==meta['other_constants']
        assert all(q['valid_process'] for q in raw[1:]);v=np.asarray([q['value'] for q in raw[1:]]);assert np.isfinite(v).all() and np.all(v>=0)
        moments=[float(np.sum(w*points[:,0]**k)) for k in range(3)];np.testing.assert_allclose(moments,[2.,0.,2/3],rtol=0,atol=2e-12)
        total=float(v@w);vectors.append(dict(log_energy_scale=float(loge),key=key,rows=len(v),reweighted=total,moments=moments))
        if loge==0:
            p=native/('native-'+'-'.join(map(str,order))+'.npz');assert sha(p)==report['native_nodes_sha256'];saved=np.load(p);np.testing.assert_array_equal(saved['values'],v);np.testing.assert_array_equal(saved['points'],points);np.testing.assert_array_equal(saved['weights'],w)
        return total
    nominal=reconstruct(0.);native_error=abs(nominal-value)/abs(nominal);assert native_error<2e-7 and native_error==report['native_error']
    for fraction in (.001,.00025):
        vals=[reconstruct(sign*fraction) for sign in (-2,-1,1,2)];fd=(vals[0]-8*vals[1]+8*vals[2]-vals[3])/(12*fraction);err=abs(fd-jac)/abs(value);saved=read(native/f'fd-0-{fraction}.json');np.testing.assert_array_equal(vals,saved['values']);assert err<3e-5 and math.isclose(fd,saved['fd'],rel_tol=2e-15);assert saved['native_cache_revalidated'] and saved['node_weights_regenerated'];checks.append(dict(step=fraction,native_fd=fd,ad=jac,scaled=err))
    assert len(vectors)==9 and rows==9*57344
    receipt=read(isolated/'receipt.json');result=read(isolated/'result.json');fixture=read(isolated/'fixture.json');assert sha(isolated/'result.json')==receipt['result_sha256'] and result['passed'] and '-I' in receipt['command']
    assert all(sha(p)==h for p,h in receipt['identity'].items());assert sha(isolated/'fixture.json')==result['explicit_fixture_sha256'];assert not result['reference_reads'] and not result['native_modules'] and not result['forbidden_attempts'];assert all(sha(p)==h for p,h in result['production_source_hashes'].items())
    assert not any('/genie-dev/' in p or '/Cellar/root/' in p or Path(p).name.startswith(('libGFw','libGPh')) for p in result['loaded_images'])
    expected=np.asarray(fixture['expected']);saved_jac=np.asarray(fixture['jacobian']);direction=np.asarray(result['direction']);cotangent=np.asarray(result['cotangent']);tangent=np.asarray(result['jvp']);adjoint=np.asarray(result['vjp']);den=abs(value)
    assert np.max(abs(np.asarray(result['eager'])-expected))/den<2e-10 and np.max(abs(np.asarray(result['compiled'])-expected))/den<2e-10
    jvp_error=float(np.max(abs(tangent-saved_jac@direction))/den);vjp_error=float(np.max(abs(adjoint-saved_jac.T@cotangent))/den);assert jvp_error<2e-8 and vjp_error<2e-8
    lhs=float(tangent@cotangent);rhs=float(direction@adjoint);dot_error=abs(lhs-rhs)/max(float(np.sum(abs(direction*adjoint))),1e-300);assert dot_error<2e-10
    files={**nidentity,**runtime['files'],**loaded,**result['production_source_hashes']}
    for p in [Path(__file__),ROOT/'scripts/qualify_photon_coherent_integrals_isolated.py',ROOT/'docs/dev/PHOTON_COHERENT_INTEGRALS.md',pure/'candidate.json',pure/'identity.json',native/'summary.json',native/'identity.json',native/'native/identity.json',native/'validator-only-source-receipt-bridge.json',native/'measure-32-8-8.json',isolated/'receipt.json',isolated/'result.json',isolated/'fixture.json',BASE/'measure-condition-v2/decimal-result.json',BASE/'measure-condition-v2/result.json',BASE/'positive-invariant-source-v2/source.json']:
        files[str(p)]=sha(p)
    for p in native.glob('*.npz'):files[str(p)]=sha(p)
    for p in cache.glob('*.json*'):files[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in files.items())
    result=dict(passed=True,independent_review=False,scope='Full physical PhotonCOHPXSec chart total, C12 +14 E=1e5 GeV; one logE coordinate; no owning continuous XML',units='GeV^-2 per nucleus',energy=1e5,target=target.pdg,probe_pdg=14,physical_bounds=bounds.tolist(),rule=config['rule'],map_version=config['map_version'],threshold_map=True,panels=panels,qualified_orders=order,refinement_orders=candidate['fine']['order'],value=value,log_energy_derivative=jac,max_native_value=native_error,value_refinement=candidate['combined_value'],full_jacobian_refinement=candidate['combined_jacobian'],native_finite_differences=checks,native_vectors=len(vectors),native_rows=rows,reconstructed_vectors=vectors,isolated=dict(jvp_scaled=jvp_error,vjp_scaled=vjp_error,duality_scaled=dot_error,raw_operator_file=str(isolated/'result.json')),focused_tests=13,science_gates=dict(value_refinement=2e-7,full_jacobian_refinement=3e-6,native_value=2e-7,native_fd=3e-5),verified_files=len(files),hashes=files,limitations=['No full tune or general energy/target/flavor qualification','Constants remain phase two; finite-bin endpoint derivatives unqualified','Raw API derivatives remain unqualified outside the recorded profile','Owning stochastic native Integral not used; actual density independently projected over full support'])
    atomic_json(out/'candidate.json',result);print({k:v for k,v in result.items() if k not in ('hashes','reconstructed_vectors')},flush=True)
if __name__=='__main__':
    with slot('PhotonCOH integral saved-vector/weight/operator readback'):main()
