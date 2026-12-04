#!/usr/bin/env python3
"""Read-only final candidate gate/manifest assembly; never performs new science."""
from pathlib import Path
import json,math
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar/full-total-continuation-v1'
read=lambda p:json.loads(Path(p).read_text())
def main():
    artifacts={}
    def load(path):
        path=Path(path);artifacts[str(path)]=sha(path);return read(path)
    prior=load(BASE/'value-candidate-v1-manifest.json');value=load(BASE/'value-convergence.json');assert value['passed']
    assert all(sha(p)==h for p,h in prior['source_files'].items())
    assert all(sha(p)==h for p,h in prior['preserved_seed_files'].items())
    assert all(sha(p)==h for p,h in prior['native_binaries'].items())
    assert all(sha(p)==h for p,h in prior['selected_artifacts'].items())
    selection=load(BASE/'selected-fixtures/selection.json');nominal=selection['value'];reports={}
    def operator(directory,mode):
        result=load(directory/(mode+'-result.json'));identity=load(directory/(mode+'-identity.json'));receipt=load(directory/(mode+'-receipt.json'));fixture=load(directory/'inputs.json')
        assert result['passed'] and result['python_isolated'] and result['mode']==mode
        assert not result['native_images'] and not result['native_modules'] and not result['forbidden_attempts']
        assert receipt['passed'] and receipt['result_sha256']==sha(directory/(mode+'-result.json')) and receipt['processing_identity']==sha(directory/(mode+'-identity.json'))
        assert result['fixture_sha256']==identity['fixture_sha256']==sha(directory/'inputs.json') and result['worker_sha256']==identity['worker_sha256']
        assert all(sha(p)==h for p,h in identity['sources'].items())
        assert all(identity['sources'].get(str(ROOT/p))==h for p,h in result['production_source_hashes'].items())
        assert math.isfinite(result['value'])
        if mode in ('jac','jvp','vjp'):assert math.isfinite(result['energy_derivative'])
        return result,fixture
    for mode in ('direct','jit','jac','jvp','vjp'):
        rows=[]
        for k in range(6):
            result,fixture=operator(BASE/f'isolated-selected-v1/panel-{k}',mode)
            assert fixture['panel']==k and fixture['energy']==1. and fixture['energy_orders']==selection['energy_orders']
            assert fixture['transfer_order']==48 and fixture['polar_order']==32 and fixture['transfer_scale']==.02
            assert result['native_relative']<3e-7;rows.append(result)
        reports[mode]=rows
    reference=reports['jvp'];gradient=sum(r['energy_derivative'] for r in reference);operator_checks=[]
    for mode,rows in reports.items():
        vd=sum(abs(a['value']-r['value']) for a,r in zip(rows,reference))/abs(nominal)
        gd=None if mode in ('direct','jit') else sum(abs(a['energy_derivative']-r['energy_derivative']) for a,r in zip(rows,reference))/abs(nominal)
        check=dict(mode=mode,value_scaled=vd,energy_derivative_scaled=gd,passed=vd<2e-10 and (gd is None or gd<2e-10));operator_checks.append(check)
        assert check['passed'],check
    refinements=[]
    for name,orders,qorder,porder in [('pure-rule-energy-v1',[24,24,24,48,24,24,2,2,2],48,32),('pure-rule-transfer-fine-v1',selection['energy_orders'],96,32),('pure-rule-polar-v1',selection['energy_orders'],48,64)]:
        summary=load(BASE/name/'summary.json');assert summary['passed']
        assert all(sha(p)==h for p,h in summary['result_hashes'].items())
        rows=[]
        for k in range(6):
            result,fixture=operator(BASE/name/f'panel-{k}','jvp')
            assert fixture['purpose']=='pure numerical rule refinement' and fixture['expected_value'] is None
            assert fixture['panel']==k and fixture['energy_orders']==orders and fixture['transfer_order']==qorder and fixture['polar_order']==porder
            rows.append(result)
        vd=sum(abs(a['value']-r['value']) for a,r in zip(rows,reference))/abs(nominal)
        gd=sum(abs(a['energy_derivative']-r['energy_derivative']) for a,r in zip(rows,reference))/abs(nominal)
        assert max(vd,gd)<3e-6,(name,vd,gd)
        assert math.isclose(vd,summary['value_sum_absolute_panel_difference_scaled'],rel_tol=1e-10,abs_tol=1e-15)
        assert math.isclose(gd,summary['energy_derivative_sum_absolute_panel_difference_scaled'],rel_tol=1e-10,abs_tol=1e-15)
        refinements.append(dict(name=name,value_scaled=vd,energy_derivative_scaled=gd,passed=True))
    coarse=load(BASE/'pure-rule-transfer-v1/summary.json');assert not coarse['passed'] and coarse['energy_derivative_sum_absolute_panel_difference_scaled']>3e-6
    fd=load(BASE/'native-energy-fd-v1/summary.json');assert fd['passed']
    assert all(sha(p)==h for p,h in fd['ad_hashes'].items())
    fdchecks=[]
    for step in (2e-5,1e-5):
        totals=[]
        for sign in (-1,1):
            total=load(BASE/f'native-energy-fd-v1/h{step:.0e}-s{sign:+d}-total.json')
            assert total['energy']==1+sign*step and sorted(p['panel'] for p in total['panels'])==list(range(6))
            assert sum(p['nodes'] for p in total['panels'])==4032
            assert all(sha(p)==h for p,h in total['summary_hashes'].items())
            totals.append(total['value'])
        derivative=(totals[1]-totals[0])/(2*step);error=abs(derivative-gradient)/abs(nominal)
        assert error<3e-5;fdchecks.append(dict(step=step,native=derivative,pure=gradient,value_scaled_error=error))
    stepdiff=abs(fdchecks[0]['native']-fdchecks[1]['native'])/abs(nominal);assert stepdiff<3e-6
    controls=load(BASE/'source-controls-cache/audit.json');assert controls['passed'] and controls['owning_continuous_physics_xml_controls']==[]
    assert all(sha(p)==d['sha256'] for p,d in controls['evidence'].items())
    tests=load(BASE/'focused-tests-observed.json');assert tests['passed'] and all(sha(p)==h for p,h in tests['source_hashes'].items())
    recovery=load(BASE/'resume-recovery-check-v1/jvp-receipt.json');assert recovery['passed'] and recovery['recovered_without_numerical_execution']
    rootreview=ROOT/'audit/continuous-campaign-2026-11-02/coherent-ar-total-review/value-result.json'
    independent=load(rootreview);assert independent['passed'] and math.isclose(independent['native_value'],nominal,rel_tol=1e-14)
    rootrefinement=ROOT/'audit/continuous-campaign-2026-11-02/coherent-ar-total-review/refinement-result.json'
    independent_refinement=load(rootrefinement);assert independent_refinement['passed']
    result=dict(schema_version=1,passed=True,candidate_ready=True,qualified_total=False,profile=prior['profile'],selected_value=nominal,selected_energy_derivative=gradient,value_checks=value['checks'],operator_checks=operator_checks,rule_refinements=refinements,native_E_fd=fdchecks,native_fd_step_scaled_difference=stepdiff,owning_continuous_physics_xml_controls=[],coarse_transfer_derivative_failure_preserved=str(BASE/'pure-rule-transfer-v1/summary.json'),scope='Complete-support deterministic ordinary AR total and selected scalar incident-energy operators at C12 +14 NC E1; original constants; zero active owning physics XML controls; root derivative/operator independent review pending',excluded=['General all-constant parameter Jacobian/VJP','Other target/current/energy profiles','Literal stochastic/default COHXSecAR Integral','Tune closure'],raw_api_status='UNQUALIFIED gradients and NaN numerical errors retained; bounded receipt is separate',inputs=artifacts)
    seal=BASE/'candidate-final-v1.json'
    if seal.exists():assert read(seal)==result
    else:atomic_json(seal,result)
    files=dict(prior['selected_artifacts']);files.update(artifacts);files[str(seal)]=sha(seal)
    for name in ('native-energy-fd-v1','pure-rule-energy-v1','pure-rule-transfer-v1','pure-rule-transfer-fine-v1','pure-rule-polar-v1','isolated-selected-v1','resume-recovery-check-v1'):
        for pattern in ('*.json','*.json.gz'):
            for p in (BASE/name).rglob(pattern):files[str(p)]=sha(p)
    sources=dict(prior['source_files']);sources.update({str(p):sha(p) for p in [Path(__file__),ROOT/'scripts/recover_coherent_ar_total_operator_receipt.py']})
    manifest=dict(schema_version=1,candidate=str(seal),candidate_sha256=sha(seal),source_files=sources,preserved_seed_files=prior['preserved_seed_files'],native_binaries=prior['native_binaries'],artifacts=files,mutable_live_inventory=str(BASE/'RUNNING.json'),scope=result['scope'])
    path=BASE/'candidate-final-v1-manifest.json'
    if path.exists():assert read(path)==manifest
    else:atomic_json(path,manifest)
    print('AR complete derivative/operator candidate ready',seal,sha(seal),path,sha(path),flush=True)
if __name__=='__main__':main()
