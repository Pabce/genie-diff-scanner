#!/usr/bin/env python3
"""Developing stationary RPA angular values against independent native cosine."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_stationary_medium as model,nuclear_nieves_stationary as geometry,nuclear_nieves_fermi as fermi,nuclear_qel_com as com,nuclear_general as nuclear,free_weak as weak
from genie_diff_scanner.core.contracts import Status
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31';GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native',type=Path);args=ap.parse_args();out=args.output.resolve()
 seed=BASE/'nuclear-nieves-fermi/pilot-v1';prior=read(seed/'identity.json');assert read(seed/'summary.json')['passed'];assert all(sha(p)==h for p,h in prior['files'].items())
 external=prior['external'];assert all(sha(p)==h for p,h in external.items());verify_xml_namespace(GENIE/'config',external)
 build_path=ROOT/'out/reference/nuclear-nieves-stationary-medium-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_nieves_stationary_medium';assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
 sources=[Path(__file__),build_path]+[ROOT/'src/genie_diff_scanner/models'/f'{p}.py' for p in ['nuclear_nieves_stationary_medium','nuclear_nieves_stationary_rpa_geometry','nuclear_nieves_stationary','nuclear_nieves_provider','nuclear_nieves_fermi','nuclear_nieves_rpa','nuclear_qel_stationary','nuclear_nieves','nuclear_nieves_tensor','nuclear_qel_com','nuclear_general','free_weak','free_weak_com','elastic_form_factors']]+[ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'scripts/validate_nuclear_smith_moniz.py',ROOT/'scripts/validate_nuclear_histogram_quadrature.py',BASE/'review-nieves-stationary/source.json',BASE/'review-nieves-stationary/status-resolution.json']
 profiles=[dict(name='LFG-Pauli',provider='LFG',table='Default',pauli=True,overrides={},probes=[14,-14]),dict(name='BR-Default-Pauli',provider='BR',table='Default',pauli=True,overrides={},probes=[14,-14])]
 identity=dict(files={**prior['files'],**{str(p):sha(p) for p in sources}},external=external,build=build,profiles=profiles,tolerances=[1e-6,1e-8],orders=[64,128],value_gate=3e-7,refinement_gate=3e-7,phi_gate=3e-12,scope='Four C12 E2 stationary states; actual LFG/BR-Default Fermi branches, Pauli/RPA on, Coulomb/Qshift/debug off, UseNuclearModel Er.025. Independent adaptive cosine and live-support logQ2 rules. Raw pilot; no nuclear average, owning native Integral or gradient promotion.')
 reuse=args.reuse_native.resolve() if args.reuse_native else None
 if reuse is not None:
  original=read(reuse/'identity.json');assert original['build']==build and original['external']==external and original['profiles']==profiles and original['tolerances']==identity['tolerances']
  identity['native_reuse']=dict(directory=str(reuse),identity_sha256=sha(reuse/'identity.json'),policy='Only complete native request/output/image receipts with identical native build/config/profiles/tolerances; pure arrays are recomputed under new source identity')
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json');checks=[]
 for index,profile in enumerate(profiles):
  folder=out/f'profile-{index}';folder.mkdir(exist_ok=True);rows=[(probe,12,6,2.,0.,0.,0.,.025,1.3,.6,.71,'UseNuclearModel') for probe in profile['probes']];native=[]
  for ti,tolerance in enumerate(identity['tolerances']):
   case=folder/f'tolerance-{ti}'
   if reuse is not None and (reuse/f'profile-{index}'/f'tolerance-{ti}'/'receipt.json').exists():case=reuse/f'profile-{index}'/f'tolerance-{ti}'
   case.mkdir(exist_ok=True);request=case/'request.txt';output=case/'native.jsonl';receipt=case/'receipt.json';content=''.join(' '.join(map(str,row))+'\n' for row in rows)
   if request.exists():assert request.read_text()==content
   else:request.write_text(content)
   command=[str(binary),str(request),str(output),str(int(profile['pauli'])),'1','VertexGenerator','1.4','1.','0.',profile['provider'],profile['table'],'0',str(tolerance)]+[f'{k}={v}' for k,v in sorted(profile['overrides'].items())]
   with slot(f'Stationary Nieves independent native profile{index} tolerance{tolerance:g}'):
    assert all(sha(p)==h for p,h in identity['files'].items())
    if receipt.exists():
     r=read(receipt);assert r['command']==command and sha(request)==r['request_sha256'] and sha(output)==r['output_sha256'] and all(sha(p)==h for p,h in r['images'].items())
    else:
     assert not output.exists();start=time.monotonic()
     with (case/'native.log').open('w') as log:run=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=180)
     run.check_returncode();meta=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}))
   time.sleep(2);meta,*nr=map(json.loads,output.read_text().splitlines());assert len(nr)==len(rows)
   assert meta['provider']==('genie::LocalFGM' if profile['provider']=='LFG' else 'genie::FGMBodekRitchie') and meta['provider_config']=='Default' and meta['lindhard_lfg_empty_target']==(profile['provider']=='LFG') and meta['lindhard_table_name']==profile['table']
   assert meta['resolved_rpa'] and not meta['resolved_coulomb'] and not meta['print_debug_data'] and meta['resolved_pauli']==profile['pauli']
   assert meta['registry']['FormFactorsAlg']['value']==dict(name='genie::LwlynSmithFFCC',config='Dipole') and meta['ff_registry']['ElasticFormFactorsModel']['value']==dict(name='genie::BBA07ELFormFactorsModel',config='Default') and meta['ff_registry']['AxialFormFactorModel']['value']==dict(name='genie::DipoleAxialFormFactorModel',config='Default')
   for key,val in profile['overrides'].items():assert meta['table_entries']['1000060120'][key.endswith(':n')]==val
   for requested,row in zip(rows,nr):
    assert [row['probe'],row['a'],row['z'],row['energy'],*row['momentum'],row['removal_input'],row['radius'],row['cosine'],row['phi'],row['binding_mode']]==list(requested)
    assert not row['assume_free'] and row['selected_shift']==0 and row['angular_panels']==16 and row['relative_tolerance']==tolerance
    assert row['angular_status']==0 and np.isfinite(row['angular_integral']) and row['angular_integral']>=0
    if profile['provider']=='BR':assert row['lindhard_kf_initial']==meta['table_entries']['1000060120'][row['probe']>0] and row['lindhard_kf_final']==meta['table_entries']['1000060120'][row['probe']<0]
    phi=np.asarray(row['phi_values']);phierror=float(np.max(abs(phi-phi[0]))/max(abs(phi[0]),1e-28));assert phierror<identity['phi_gate']
    assert abs(row['public_bridge']-row['value'])/max(abs(row['value']),1e-28)<3e-12
   native.append((meta,nr,output));print({'profile':index,'native_tolerance':tolerance,'values':[r['angular_integral'] for r in nr]},flush=True)
  meta,nr,native_output=native[-1];parameters={k:float(v['value']) for group in ['registry','elastic_registry','axial_registry'] for k,v in meta[group].items() if k in weak.cc_parameter_keys()};assert set(parameters)==set(weak.cc_parameter_keys());keys=tuple(parameters);pv=jnp.asarray(list(parameters.values()))
  for ri,row in enumerate(nr):
   expected=row['angular_integral'];native_refine=abs(expected-native[0][1][ri]['angular_integral'])/max(abs(expected),1e-28);assert native_refine<identity['refinement_gate']
   spec=com.Spec(nuclear.Target(12,6,row['probe']>0),row['probe'],'UseNuclearModel',profile['pauli']);state=model.State(*(jnp.asarray(row[k]) for k in ['removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf']))
   options=dict(radius=row['radius'],local_branch=profile['provider']=='LFG',table={int(k):tuple(v) for k,v in meta['table_entries'].items()},hbarc=meta['pauli_hbarc'],gf=meta['gf'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min'])
   inputs=fermi.resolve(spec.target,options['radius'],local_branch=options['local_branch'],table=options['table'],hbarc=options['hbarc'])
   np.testing.assert_allclose([inputs.kf_initial,inputs.kf_final],[row['lindhard_kf_initial'],row['lindhard_kf_final']],rtol=3e-15,atol=0)
   records=[]
   for order in identity['orders']:
    done=folder/f'row-{ri}-order{order}.json'
    with slot(f'Stationary Nieves pure profile{index} row{ri} order{order}'):
     assert all(sha(p)==h for p,h in identity['files'].items())
     if done.exists():r=read(done);assert r['identity']==ident and r['native_sha256']==sha(native_output)
     else:
      start=time.monotonic();fn=jax.jit(lambda p:model.integral(dict(zip(keys,p)),state,spec,row['energy'],order=order,**options));prediction=fn(pv);value=float(prediction.values[0]);status=int(prediction.value_status[0]);region=geometry.support(state,spec,row['energy'],lindhard_kf_initial=inputs.kf_initial,lindhard_kf_final=inputs.kf_final,q2_min=meta['q2_min']);error=abs(value-expected)/max(abs(expected),1e-28)
      r=dict(identity=ident,native_sha256=sha(native_output),value=value,status=status,gradient_status=int(prediction.gradient_status[0]),native=expected,relative=error,order=order,active_roots=np.asarray(region.active_roots).tolist(),support=[float(region.low),float(region.high)],seconds=time.monotonic()-start);save(done,r)
     assert r['status'] in [Status.OK,Status.PHYSICAL_ZERO] and np.isfinite(r['value']) and r['relative']<identity['value_gate'],r
    time.sleep(2);records.append(r);print(r,flush=True)
   refine=abs(records[-1]['value']-records[0]['value'])/max(abs(expected),1e-28);assert refine<identity['refinement_gate'];checks.append(dict(profile=index,row=ri,probe=row['probe'],native=expected,native_refinement=native_refine,pure_refinement=refine,agreement=records[-1]['relative'],active_roots=records[-1]['active_roots']))
  save(out/'progress.json',dict(completed_profiles=index+1,checks=checks))
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],checks=checks,maximum_relative=max(r['agreement'] for r in checks),maximum_pure_refinement=max(r['pure_refinement'] for r in checks),maximum_native_refinement=max(r['native_refinement'] for r in checks),gradients_qualified=False))
if __name__=='__main__':main()
