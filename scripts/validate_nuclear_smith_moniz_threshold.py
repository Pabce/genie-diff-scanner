#!/usr/bin/env python3
"""Public native Q2-bound values and moving-input derivatives, resumable."""
import argparse,hashlib,json,os,subprocess,time,math
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz as sm,nuclear_smith_moniz_threshold as phase
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz-q2'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
STATE=('initial_mass','final_mass','target_mass','lepton_mass','fermi_momentum','binding_energy','residual_mass','energy')


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 prior=read(BASE.parent/'nuclear-smith-moniz/pilot-v2/identity.json');external=prior['external'];assert all(sha(p)==v for p,v in external.items());verify_xml_namespace(GENIE/'config',external)
 build_path=ROOT/'out/reference/nuclear-smith-moniz-threshold-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_smith_moniz_threshold';assert sha(binary)==build['binary_sha256'] and all(sha(p)==v for p,v in build['sources'].items())
 cases=[[a,z,p,e,q] for a,z in ((4,2),(12,6),(208,82)) for p in (12,-12,14,-14,16,-16) for e,q in ((8.,.5),)]
 sources=[Path(__file__),build_path,ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz_threshold.py',ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz.py',ROOT/'scripts/validate_nuclear_histogram_quadrature.py',ROOT/'scripts/validate_nuclear_smith_moniz.py',GENIE/'src/Physics/QuasiElastic/XSection/SmithMonizUtils.cxx',GENIE/'src/Physics/QuasiElastic/XSection/SmithMonizUtils.h']
 identity={'files':{str(p):sha(p) for p in sources},'external':external,'build':build,'cases':cases,'jax':jax.__version__,'steps':[1e-5,3e-6],'energy_steps':[1e-6,3e-7],'target_and_residual_mass_steps':[1e-6,3e-7],'value_gate':3e-12,'refinement_gate':3e-12,'gradient_scaled_gate':3e-7,'scope':'Equation-defined regular endothermic threshold against independently refined linked native gap; default public minimizer threshold retained unpromoted; no full totals'}
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 def native(label,rows,settings):
  folder=out/label;folder.mkdir(exist_ok=True);request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'native.receipt.json';content=''.join(' '.join(map(str,row))+'\n' for row in rows)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  command=[str(binary),str(request),str(output)]+[f'{k}={v}' for k,v in settings.items()]
  if receipt.exists():
   rec=read(receipt);assert rec.get('requested_command',rec['command'])==command and rec['request_sha256']==sha(request) and rec['output_sha256']==sha(output);assert all(sha(p)==v for p,v in rec['images'].items())
   if 'reused_from' in rec:assert sha(rec['reused_from'])==rec['original_receipt_sha256'] and read(rec['reused_from'])['command']==rec['command']
  else:
   assert not output.exists();start=time.monotonic()
   with (folder/'native.log').open('w') as log:p=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT)
   assert p.returncode==0,'Inspect preserved native failure';meta=json.loads(output.read_text().splitlines()[0]);save(receipt,{'command':command,'request_sha256':sha(request),'output_sha256':sha(output),'seconds':time.monotonic()-start,'images':{p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}})
  meta,*data=[json.loads(line) for line in output.read_text().splitlines()];assert len(data)==len(rows);assert meta['fermi_table_name']==settings['FermiMomentumTable'] and meta['table_fallback_allowed'] is False
  assert (str(meta['utility_registry']['RFG-UseParametrization']['value']).lower() in ('1','true'))==bool(settings['RFG-UseParametrization'])
  for key,value in settings.items():
   if key.startswith('KF@'):
    cell,species=key[3:].split(':');assert meta['table_entries'][cell][species=='n']==value
   elif key.startswith('RFG-NucRemovalE@'):assert float(meta['utility_registry'][key]['value'])==value
  for case,row in zip(rows,data):
   assert [row[k] for k in ('a','z','probe','q2')]==[case[0],case[1],case[2],case[4]] and row['valid_process']
   assert row['state_before']['energy']==case[3] and row['globally_allowed_phase_space_asserted'] is False
   for key in STATE:assert row['state'][key]==row['state_before'][key]+settings.get('Delta:'+key,0.)
  return meta,data
 def xrow(row):return np.array([row['state'][key] for key in STATE[:-1]])
 def threshold(x):return phase.threshold(sm.Medium(*x[:6]),x[6]).value
 vector=jax.jit(jax.vmap(threshold));results=[]
 for table in ('Default','SuSA'):
  for param in (False,True):
   name=f'{table}-param{param}';settings={'FermiMomentumTable':table,'RFG-UseParametrization':int(param)}
   with slot('Smith-Moniz equation threshold values '+name):
    assert all(sha(p)==v for p,v in identity['files'].items());meta,rows=native(name,cases,settings);x=np.stack([xrow(row) for row in rows]);expected=np.array([row['refined_fine'] for row in rows]);actual=np.asarray(vector(x));assert np.isfinite(actual).all()
    normalizer=np.maximum(abs(expected),1.);err=float(np.max(abs(actual-expected)/normalizer));assert err<identity['value_gate'],err
    states=[phase.threshold(sm.Medium(*xx[:6]),xx[6]) for xx in x];assert all(bool(r.valid) for r in states)
    coarse=np.array([r['refined_coarse'] for r in rows]);refinement=float(np.max(abs(coarse-expected)/normalizer));assert refinement<identity['refinement_gate']
    native_gap=np.array([r['refined_minimum_gap'] for r in rows]);pure_gap=np.array([float(phase._gap(jnp.asarray(xx),r['refined_fine'],r['refined_minimum_q2'])) for xx,r in zip(x,rows)]);gap_error=float(np.max(abs(native_gap-pure_gap)));assert gap_error<3e-12
    default=np.array([r['native_threshold'] for r in rows]);default_error=float(np.max(abs(default-actual)));default_relative=float(np.max(abs(default-actual)/actual))
    result={'profile':name,'points':len(rows),'maximum_scaled_value':err,'refinement':refinement,'native_gap_equation_max_absolute':gap_error,'ties':sum(bool(r.tie) for r in states),'branches':[int(r.branch) for r in states],'native_refined':expected.tolist(),'native_default':default.tolist(),'pure':actual.tolist(),'maximum_default_absolute':default_error,'maximum_default_relative':default_relative,'default_threshold_promoted':False};save(out/name/'comparison.json',result);results.append(result)
   time.sleep(2)
 save(out/'summary.json',{'passed':True,'scope':identity['scope'],'native_value_points':sum(r['points'] for r in results),'maximum_scaled_value':max(r['maximum_scaled_value'] for r in results),'maximum_refinement':max(r['refinement'] for r in results),'maximum_native_equation_difference':max(r['native_gap_equation_max_absolute'] for r in results),'maximum_default_absolute':max(r['maximum_default_absolute'] for r in results),'maximum_default_relative':max(r['maximum_default_relative'] for r in results),'default_threshold_or_derivatives_or_full_totals_promoted':False})
 print('Smith-Moniz equation-defined threshold value pilot complete',flush=True)
if __name__=='__main__':main()
