#!/usr/bin/env python3
"""Frozen source/artifact hash manifest for a named AR candidate checkpoint."""
from pathlib import Path
import argparse,json,subprocess
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar/full-total-continuation-v1'
read=lambda p:json.loads(Path(p).read_text())
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--name',required=True);args=ap.parse_args();assert args.name.replace('-','').isalnum()
    source_names=['src/genie_diff_scanner/models/coherent_ar_total_panels.py','src/genie_diff_scanner/models/coherent_ar_total_composite.py','tests/test_coherent_ar_total_panels.py','tests/test_coherent_ar_total_composite.py','reference/coherent_ar_total_chart.cxx','reference/coherent_ar_projection_grouped.cxx','docs/dev/COHERENT_AR_TOTAL_CONTINUATION.md']
    source_names += ['scripts/'+n for n in ['diagnose_coherent_ar_total_axes.py','pilot_coherent_ar_total_panels.py','build_coherent_ar_total_chart_reference.py','check_coherent_ar_total_chart.py','refine_coherent_ar_total_panels.py','coherent_ar_total_isolated_worker.py','run_coherent_ar_total_isolated.py','build_coherent_ar_projection_grouped_reference.py','check_coherent_ar_projection_grouped.py','refine_coherent_ar_total_panels_grouped.py','audit_coherent_ar_total_controls.py','run_coherent_ar_total_native_fd.py','prepare_coherent_ar_total_fixtures.py','run_coherent_ar_total_operators.py','coherent_ar_total_isolated_refinement_worker.py','run_coherent_ar_total_refinement_isolated.py','run_coherent_ar_total_rule_refinement.py','run_coherent_ar_total_transfer96_refinement.py','readback_coherent_ar_total_value.py','watch_coherent_ar_total_running.py','snapshot_coherent_ar_total_candidate.py']]
    value=read(BASE/'value-convergence.json');assert value['passed']
    artifacts={BASE/'value-convergence.json',BASE/'focused-tests-observed.json',BASE/'source-controls-cache/audit.json',BASE/'independent-native-chart/summary.json',BASE/'grouped-observer-check/summary.json',BASE/'selected-fixtures/selection.json',BASE/'pure-rule-energy-v1/summary.json',BASE/'pure-rule-transfer-v1/summary.json'}
    artifacts.update(Path(p) for p in value['inputs'])
    for stage in ['panel-all-e12-q48','panel-resonance-e24-q48','panel-nonres-e12-q48-p64','panel-resonance-e24-q48-p64','panel-nonres-e24-q24','panel-resonance-e24-q24','panel-resonance-e48-q24']:
        directory=BASE/stage;artifacts.update(directory.glob('*.json'))
        for child in ('chart','density'):
            artifacts.update((directory/child).glob('*.json'));artifacts.update((directory/child/'cache').glob('*.json'));artifacts.update((directory/child/'cache').glob('*.json.gz'))
    for k in range(6):
        artifacts.add(BASE/f'selected-fixtures/panel-{k}.json')
        for name in ('jvp-result.json','jvp-receipt.json','jvp-identity.json','inputs.json'):artifacts.add(BASE/f'isolated-selected-v1/panel-{k}'/name)
    for directory in ['source-controls-cache','grouped-observer-check','independent-native-chart','sources-before-partial-api']:
        artifacts.update(p for p in (BASE/directory).rglob('*') if p.is_file() and '/-attempt-' not in str(p))
    plan=read(BASE.parent/'full-total-source-v1/plan.json');preserved={p:h for p,h in plan['files'].items()};assert all(sha(p)==h for p,h in preserved.items())
    fine=BASE/'pure-rule-transfer-fine-v1/summary.json';polar=BASE/'pure-rule-polar-v1/summary.json';fd=BASE/'native-energy-fd-v1/summary.json'
    for p in (fine,polar,fd):
        if p.exists():artifacts.add(p)
    result=dict(schema_version=1,name=args.name,profile=dict(A=12,Z=6,probe=14,current='NC',energy_GeV=1.,support='complete ordinary native wrapper/current support',units='GeV^-2 per nucleus'),
        repository=dict(path=str(ROOT),branch=subprocess.check_output(['git','-C',str(ROOT),'branch','--show-current'],text=True).strip(),head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),candidate_sources='Uncommitted source bytes are pinned separately; repository HEAD alone is not their identity'),
        statuses=dict(value_convergence='passed',native_selected_density_and_independent_measure='passed',owning_physics_xml_controls=0,energy_rule_E_derivative='passed',transfer24_to48_E_derivative='failed_preserved',transfer48_to96_E_derivative=read(fine)['passed'] if fine.exists() else 'pending',polar_E_derivative=read(polar)['passed'] if polar.exists() else 'pending',native_two_step_E_FD=read(fd)['passed'] if fd.exists() else 'pending',isolated_selected_operators='JVP complete; direct/JIT/Jac/VJP stages remain required',general_constant_parameter_derivatives='not_qualified',literal_native_Integral='not_claimed',tune='not_qualified'),
        selected_value=value['native_value'],selected_raw_energy_derivative=value['raw_pure_energy_derivative'],value_checks=value['checks'],value_gate=3e-6,native_gate=3e-7,qualified_total=False,
        source_files={str(ROOT/p):sha(ROOT/p) for p in source_names},preserved_seed_files=preserved,
        selected_artifacts={str(p):sha(p) for p in sorted(artifacts)},mutable_live_inventory=str(BASE/'RUNNING.json'),
        native_binaries={str(ROOT/'out/reference'/n):sha(ROOT/'out/reference'/n) for n in ('coherent_ar_projection','coherent_ar_projection_grouped','coherent_ar_total_chart')},
        schema_paths=dict(value=str(BASE/'value-convergence.json'),selection=str(BASE/'selected-fixtures/selection.json'),owning_controls=str(BASE/'source-controls-cache/audit.json'),energy_derivative_refinement=str(BASE/'pure-rule-energy-v1/summary.json'),failed_coarse_transfer_derivative=str(BASE/'pure-rule-transfer-v1/summary.json'),fine_transfer_derivative=str(fine),polar_derivative=str(polar),native_E_FD=str(fd),operator_panels=str(BASE/'isolated-selected-v1')))
    path=BASE/(args.name+'-manifest.json')
    if path.exists():assert read(path)==result
    else:atomic_json(path,result)
    print('AR candidate manifest',path,sha(path),'sources',len(source_names),'artifacts',len(artifacts),flush=True)
if __name__=='__main__':main()
