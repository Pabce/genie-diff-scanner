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
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz-threshold'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
STATE=('initial_mass','final_mass','target_mass','lepton_mass','fermi_momentum','binding_energy','residual_mass','energy')


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 prior=read(BASE.parent/'nuclear-smith-moniz/pilot-v2/identity.json');external=prior['external'];assert all(sha(p)==v for p,v in external.items());verify_xml_namespace(GENIE/'config',external)
 build_path=ROOT/'out/reference/nuclear-smith-moniz-threshold-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_smith_moniz_threshold';assert sha(binary)==build['binary_sha256'] and all(sha(p)==v for p,v in build['sources'].items())
 cases=[[a,z,p,e,q] for a,z in ((4,2),(12,6),(208,82)) for p in (12,-12,14,-14,16,-16) for e,q in ((8.,.5),)]
 sources=[Path(__file__),build_path,ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz_threshold.py',ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz.py',ROOT/'scripts/validate_nuclear_histogram_quadrature.py',ROOT/'scripts/validate_nuclear_smith_moniz.py',GENIE/'src/Physics/QuasiElastic/XSection/SmithMonizUtils.cxx',GENIE/'src/Physics/QuasiElastic/XSection/SmithMonizUtils.h']
 identity={'cache_sources':{version:sha(BASE/version/'identity.json') for version in ('pilot-v1','xml-v1','xml-v2','xml-v3','xml-v4','xml-v5')},'files':{str(p):sha(p) for p in sources},'external':external,'build':build,'cases':cases,'jax':jax.__version__,'steps':[1e-5,3e-6],'energy_steps':[1e-6,3e-7],'target_and_residual_mass_steps':[6e-8,3e-8],'residual_mass_steps':[8e-8,6e-8],'target_and_residual_mass_stencil':'five-point central; branch checked at all four nodes','value_gate':3e-12,'refinement_gate':3e-12,'gradient_scaled_gate':3e-7,'scope':'Equation-defined regular endothermic threshold against independently refined linked native gap; default public minimizer threshold retained unpromoted; no full totals'}
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 def native(label,rows,settings):
  folder=out/label;folder.mkdir(exist_ok=True);request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'native.receipt.json';content=''.join(' '.join(map(str,row))+'\n' for row in rows)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  command=[str(binary),str(request),str(output)]+[f'{k}={v}' for k,v in settings.items()]
  if not receipt.exists():
   for oldpath in [p for version in ('pilot-v1','xml-v1','xml-v2','xml-v3','xml-v4','xml-v5') for p in (BASE/version).rglob('native.receipt.json')]:
    old=read(oldpath)
    if old['command'][0]!=str(binary) or old['command'][3:]!=command[3:] or old['request_sha256']!=sha(request):continue
    assert all(sha(p)==v for p,v in old['images'].items())
    assert sha(old['command'][1])==old['request_sha256'] and sha(old['command'][2])==old['output_sha256']
    assert not output.exists();output.write_bytes(Path(old['command'][2]).read_bytes())
    save(receipt,{**old,'requested_command':command,'reused_from':str(oldpath),'original_receipt_sha256':sha(oldpath)})
    break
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
 vector=jax.jit(jax.vmap(threshold));derivative=jax.jit(jax.vmap(jax.jacfwd(threshold)));results=[];baseline=None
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
    if table=='SuSA' and not param:baseline=[r for r in rows if r['a']==12 or (r['a']==208 and abs(r['probe'])==14)]
   time.sleep(2)
 # Eight states cover all six C12 flavors and both corrected Pb208 muon branches.
 selected=[[r['a'],r['z'],r['probe'],r['state']['energy'],r['q2']] for r in baseline];x=np.stack([xrow(r) for r in baseline]);normalizer=np.maximum(abs(np.array([r['refined_fine'] for r in baseline])),1.)
 def native_branch(r):
  tol=512*np.finfo(float).eps*max(1.,abs(r['refined_fine']))
  if r['analytic_nuclear']>=r['analytic_bound'] and abs(r['refined_fine']-r['analytic_nuclear'])<tol:return 'nuclear'
  if r['analytic_bound']>r['analytic_nuclear'] and abs(r['refined_fine']-r['analytic_bound'])<tol:return 'bound'
  # Golden minimization may choose a rounded interior neighbor of an exact
  # endpoint. Its implementation enum is not a physical topology label.
  # Strict convexity identifies the active endpoint by the nonzero slope.
  st=r['state'];mi=st['initial_mass'];mf=st['final_mass'];ml=st['lepton_mass'];kf=st['fermi_momentum'];er=st['binding_energy'];e=r['refined_fine'];q=r['refined_minimum_q2']
  u=math.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf;a=(q+mf*mf-b)/2
  slope=(u-kf*(a+b)/math.sqrt(a*a+b*q))/(2*b)-e*ml*ml/(q+ml*ml)**2+1/(4*e)
  assert math.isfinite(slope) and abs(slope)>128*np.finfo(float).eps,'Unclassified corrected native tangent'
  return 'corrected-'+str(0 if slope>0 else 1)
 topology=[native_branch(r) for r in baseline]
 pure_path=out/'pure-derivatives.json'
 with slot('Smith-Moniz threshold all7 moving-input derivatives'):
  if pure_path.exists():pure=read(pure_path);assert pure['source_identity']==sha(out/'identity.json')
  else:
   jac=np.asarray(derivative(x));assert np.isfinite(jac).all();pure={'source_identity':sha(out/'identity.json'),'x':x.tolist(),'value':np.asarray(vector(x)).tolist(),'jacobian':jac.tolist(),'native_branches':topology};save(pure_path,pure)
  assert np.array_equal(np.asarray(pure['x']),x);jac=np.asarray(pure['jacobian'])
 time.sleep(2)
 coordinates=list(STATE[:-1])+[f'XML:{kind}:{a}' for a in (12,208) for kind in ('kf_p','kf_n','binding')];checks=[]
 for i,key in enumerate(coordinates):
  complete=out/f'coordinate-{i:02d}.json'
  if complete.exists():
   r=read(complete);assert r['source_identity']==sha(out/'identity.json') and all(sha(p)==v for p,v in r['files'].items());checks.extend(r['checks']);continue
  xml=key.startswith('XML:');kind=key.split(':')[1] if xml else None;mass=int(key.split(':')[2]) if xml else None
  index=STATE.index(key) if not xml else 4 if kind.startswith('kf') else 5
  mask=np.ones(len(x),dtype=bool) if not xml else np.array([r['a']==mass and (kind=='binding' or (r['probe']<0)==(kind[-1]=='p')) for r in baseline])
  scale=float(max(np.max(abs(x[mask,index])),.01));records=[];paths=[]
  with slot(f'Smith-Moniz threshold coordinate {i+1}/{len(coordinates)} {key}'):
   assert all(sha(p)==v for p,v in identity['files'].items())
   fractions=identity['residual_mass_steps'] if key=='residual_mass' else identity['target_and_residual_mass_steps'] if key=='target_mass' else identity['steps']
   for fraction in fractions:
    h=fraction*scale;pair=[];coarse_pair=[]
    five_point=key in ('target_mass','residual_mass')
    for sign in ((-2,-1,1,2) if five_point else (-1,1)):
     settings={'FermiMomentumTable':'SuSA','RFG-UseParametrization':0};rows=[row.copy() for row in selected]
     if xml:
      center=float(x[mask,index][0]);assert np.all(x[mask,index]==center)
      pdg=1000000000+(6 if mass==12 else 82)*10000+mass*10
      param=f'KF@{pdg}:'+kind[-1] if kind.startswith('kf') else f'RFG-NucRemovalE@Pdg={pdg}'
      settings[param]=center+sign*h
     else:settings['Delta:'+key]=sign*h
     label=f'coordinate-{i:02d}-h{fraction:g}-s{sign}';meta,data=native(label,rows,settings);pair.append(np.array([r['refined_fine'] for r in data]));coarse_pair.append(np.array([r['refined_coarse'] for r in data]));paths.extend((out/label/n for n in ('request.txt','native.jsonl','native.receipt.json')))
     assert [native_branch(r) for r in data]==topology,('Native threshold branch changed',key,fraction,sign)
     for j,r in enumerate(data):
      desired=x[j,index]+(sign*h if mask[j] else 0.)
      assert abs(r['state'][STATE[index]]-desired)<4*np.finfo(float).eps*max(1,abs(desired))
    stencil=lambda v:(v[0]-8*v[1]+8*v[2]-v[3])/(12*h) if five_point else (v[1]-v[0])/(2*h)
    fd=stencil(pair);coarse_fd=stencil(coarse_pair);ad=jac[:,index]*mask
    error=float(np.max(abs(fd-ad)*scale/normalizer));refinement=float(np.max(abs(fd-coarse_fd)*scale/normalizer));record={'key':key,'step':h,'scaled_error':error,'native_derivative_refinement':refinement,'native_fd':fd.tolist(),'analytic':ad.tolist()};save(out/f'coordinate-{i:02d}-h{fraction:g}-comparison.json',record);assert max(error,refinement)<identity['gradient_scaled_gate'],record;records.append(record)
   r={'source_identity':sha(out/'identity.json'),'checks':records,'files':{str(p):sha(p) for p in paths}};save(complete,r);checks.extend(records);save(out/'progress.json',{'completed':i+1,'required':len(coordinates),'maximum_scaled_fd':max(c['scaled_error'] for c in checks)});print({'coordinate':key,'completed':i+1,'max_scaled_fd':max(c['scaled_error'] for c in records)},flush=True)
  time.sleep(2)
 save(out/'summary.json',{'passed':True,'scope':identity['scope'],'native_value_points':sum(r['points'] for r in results),'maximum_scaled_value':max(r['maximum_scaled_value'] for r in results),'maximum_refinement':max(r['refinement'] for r in results),'maximum_native_equation_difference':max(r['native_gap_equation_max_absolute'] for r in results),'maximum_default_absolute':max(r['maximum_default_absolute'] for r in results),'maximum_default_relative':max(r['maximum_default_relative'] for r in results),'coordinates':len(coordinates),'two_step_checks':len(checks),'maximum_scaled_fd':max(c['scaled_error'] for c in checks),'maximum_derivative_refinement':max(c['native_derivative_refinement'] for c in checks),'default_threshold_or_full_totals_promoted':False})
 print('Smith-Moniz equation-defined threshold qualification complete',flush=True)
if __name__=='__main__':main()
