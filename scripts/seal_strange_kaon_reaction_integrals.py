"""Manifest selected reaction evidence after complete saved-science readbacks."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/strange-kaon-reaction-integrals'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');t.replace(p)
def main():
 profiles={}
 for reaction in ('NP','PP'):
  path=BASE/reaction/'numpy-readback-v1/result.json';r=json.loads(path.read_text());assert r['passed'] and r['native_vectors']==49 and r['resume_evaluations']==0
  profiles[reaction]={k:r[k] for k in ('value','value_refinement','scaled_jacobian_refinement','native_value_relative','native_rows','max_scaled_six_FD','isolated_errors','resume_evaluations')};profiles[reaction]['readback']=dict(path=str(path.relative_to(ROOT)),sha256=sha(path))
  assert all(sha(p)==h for p,h in r['files'].items()) and all(sha(p)==h for p,h in r['source_identity']['sources'].items())
  iso=json.loads((BASE/reaction/'isolated-v1/identity.json').read_text());assert all(sha(p)==h for p,h in iso['physics_sources'].items())
 sumfile=BASE/'channel-sum-v1/result.json';s=json.loads(sumfile.read_text());assert s['passed'] and all(sha(p)==h for p,h in s['files'].items())
 assert s['retained_child_positivity']['all_positive'] and s['retained_child_positivity']['retained_child_integrals']==147
 assert sha(s['operator_evidence']['artifact']['path'])==s['operator_evidence']['artifact']['sha256']
 tests=json.loads((BASE/'tests.json').read_text());assert tests['passed'] and tests['tests']==16 and all(sha(p)==h for p,h in tests['sources'].items()) and all(sha(p)==h for p,h in tests['logs'].items())
 acceptance=ROOT/'audit/continuous-campaign-2026-11-02/kaon-review/acceptance.json';a=json.loads(acceptance.read_text());nnmanifest=ROOT/a['selected_artifacts']['path'];assert sha(nnmanifest)==a['selected_artifacts']['sha256']
 candidate=dict(state='candidate_bounded_NP_PP_and_source_complete_single_kaon_reaction_sum',independent_review_pending=True,algorithm='genie::AlamSimoAtharVacasSKPXSec2014',target_pdg=1000060120,probe_pdg=14,energy_GeV=2.,units='GeV^-2 per nucleus',profiles=profiles,reaction_sum={k:s[k] for k in ('value','native_value','value_refinement','scaled_jacobian_refinement','native_value_relative','max_scaled_six_FD','components','component_order','component_prediction','operator_evidence','retained_child_positivity')},sum_readback=dict(path=str(sumfile.relative_to(ROOT)),sha256=sha(sumfile)),new_native_configurations=98,new_native_density_rows=sum(p['native_rows'] for p in profiles.values()),owning_XML_controls=6,two_step_five_point_FD_checks_per_reaction=12,focused_tests=16,NN_dependency_manifest=dict(path=str(nnmanifest.relative_to(ROOT)),sha256=sha(nnmanifest),payload_files=186,payload_bytes=122383952),failed_attempt=dict(path=str((BASE/'NP/pure-v1/failure.json').relative_to(ROOT)),log=str((BASE/'NP/pure-v1/rule-16-16-32.log').relative_to(ROOT)),description='180-second compilation timeout; no saved completed numerical stage. Preserved; v2 uses atomic per-stage checkpoints and 360-second cap without relaxing gates.'),manifest=str((BASE/'integration-manifest.json').relative_to(ROOT)),full_tune_qualified=False,native_stochastic_Integral_compared=False,limitations=['Only recorded C12 positive-muon-neutrino E2 stationary-hit ordinary-density profile and XML point','No nuclear momentum average or full inclusive/named-tune closure','Mass and kinematic derivatives remain unqualified','Raw production gradient statuses remain UNQUALIFIED; external numerical checks are separate','Rule refinement diagnostics are not rigorous error bounds or model uncertainty'])
 save(BASE/'candidate.json',candidate)
 sources=[ROOT/'docs/dev/STRANGE_KAON_REACTION_INTEGRALS.md',ROOT/'src/genie_diff_scanner/models/strange_kaon_reaction_integrals.py',ROOT/'src/genie_diff_scanner/models/strange_kaon_channel_sum.py',ROOT/'tests/test_strange_kaon_reaction_integrals.py',ROOT/'tests/test_strange_kaon_reaction_integral_stages.py',ROOT/'tests/test_strange_kaon_channel_sum.py']
 sources += [ROOT/'scripts'/n for n in ('qualify_strange_kaon_reaction_integrals_pure.py','qualify_strange_kaon_reaction_integrals_pure_v2.py','qualify_strange_kaon_reaction_integrals_native.py','qualify_strange_kaon_reaction_integrals_isolated.py','strange_kaon_reaction_integrals_isolated_worker.py','readback_strange_kaon_reaction_integrals.py','readback_strange_kaon_channel_sum.py','seal_strange_kaon_reaction_integrals.py')]
 files=sources+[p for p in BASE.rglob('*') if p.is_file() and p.suffix in ('.json','.npz') and p.name not in ('integration-manifest.json','final-readback-run.json') and not any(v in p.parts for v in ('home','cwd','cache'))]
 files += [Path(p) for p in tests['logs']]+[BASE/'NP/pure-v1/rule-16-16-32.log']
 files=sorted({p.resolve() for p in files});paths=BASE/'integration-paths.txt';paths.write_text('\n'.join(str(p.relative_to(ROOT)) for p in files+[paths,BASE/'integration-manifest.json'])+'\n');files.append(paths)
 entries=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)]
 manifest=dict(schema=1,workspace=str(ROOT),scope=candidate['state'],selected_files_including_manifest=len(entries)+1,selected_payload_bytes_excluding_manifest=sum(x['bytes'] for x in entries),selected_total_bytes_including_manifest=0,manifest_self_hash_omitted=True,files=entries)
 dest=BASE/'integration-manifest.json'
 for _ in range(8):
  save(dest,manifest);size=manifest['selected_payload_bytes_excluding_manifest']+dest.stat().st_size
  if size==manifest['selected_total_bytes_including_manifest']:break
  manifest['selected_total_bytes_including_manifest']=size
 else:raise RuntimeError('Manifest byte count failed to settle')
 print(json.dumps(dict(candidate=str(BASE/'candidate.json'),candidate_sha256=sha(BASE/'candidate.json'),manifest=str(dest),manifest_sha256=sha(dest),files=manifest['selected_files_including_manifest'],bytes=manifest['selected_total_bytes_including_manifest']),indent=2))
if __name__=='__main__':main()
