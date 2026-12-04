#!/usr/bin/env python3
"""Public native Q2-bound values and moving-input derivatives, resumable."""
import argparse,hashlib,json,os,subprocess,time,math
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz as sm,nuclear_smith_moniz_q2 as phase
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz-q2'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
STATE=('initial_mass','final_mass','target_mass','lepton_mass','fermi_momentum','binding_energy','residual_mass','energy')

def native_topology(row):
 """Classify recorded native endpoints away from coincident boundaries.

 This is a finite-difference acceptance check only. The arithmetic allowance
 handles independent CM recomputation; it is not a model support tolerance.
 """
 st=row['state'];e=st['energy'];mt=st['target_mass'];ml=st['lepton_mass'];w=st['residual_mass']+st['final_mass'];ss=2*e*mt+mt*mt
 en=(ss-mt*mt)/(2*math.sqrt(ss));el=(ss+ml*ml-w*w)/(2*math.sqrt(ss));pl=math.sqrt(el*el-ml*ml);cm=(2*en*(el-pl)-ml*ml,2*en*(el+pl)-ml*ml)
 eps=np.finfo(float).eps;labels=[]
 for i in (0,1):
  q=row['bounds'][i];matches=[]
  if abs(q-cm[i])<=512*eps*max(1.,abs(cm[i])):matches.append('nuclear_CM')
  if abs(row['gap1_endpoints'][i])<=128*eps*max(1.,e):matches.append('fermi_lepton_root')
  if i==0 and abs(row['gap2_endpoints'][i])<=128*eps*max(1.,e):matches.append('nuclear_fermi_root')
  assert len(matches)==1,('Indeterminate native endpoint topology',row,matches)
  labels.append(matches[0])
 return labels


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 prior=read(BASE.parent/'nuclear-smith-moniz/pilot-v2/identity.json');external=prior['external'];assert all(sha(p)==v for p,v in external.items());verify_xml_namespace(GENIE/'config',external)
 build_path=ROOT/'out/reference/nuclear-smith-moniz-q2-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_smith_moniz_q2';assert sha(binary)==build['binary_sha256'] and all(sha(p)==v for p,v in build['sources'].items())
 cases=[[a,z,p,e,q] for a,z in ((4,2),(12,6),(208,82)) for p in (12,-12,14,-14,16,-16) for e,q in ((8.,.5),(20.,.5))]
 sources=[Path(__file__),build_path,ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz_q2.py',ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz.py',ROOT/'scripts/validate_nuclear_histogram_quadrature.py',ROOT/'scripts/validate_nuclear_smith_moniz.py',GENIE/'src/Physics/QuasiElastic/XSection/SmithMonizUtils.cxx',GENIE/'src/Physics/QuasiElastic/XSection/SmithMonizUtils.h']
 identity={'cache_sources':{str(BASE/d):sha(BASE/d/'identity.json') for d in ('pilot-v1','xml-v2')},'files':{str(p):sha(p) for p in sources},'external':external,'build':build,'cases':cases,'jax':jax.__version__,'steps':[1e-5,3e-6],'energy_steps':[1e-6,3e-7],'target_and_residual_mass_steps':[1e-6,3e-7],'value_gate':3e-12,'gradient_scaled_gate':3e-7,'scope':'Regular public nuclear Q2 overlap, above native threshold fixtures, actual native residual mass; four table/parametrization profiles and C12 input/selected XML derivatives; native threshold/fallbacks/full totals unqualified'}
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 def native(label,rows,settings):
  folder=out/label;folder.mkdir(exist_ok=True);request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'native.receipt.json';content=''.join(' '.join(map(str,row))+'\n' for row in rows)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  command=[str(binary),str(request),str(output)]+[f'{k}={v}' for k,v in settings.items()]
  # Import immutable native vectors only by exact request/settings/binary/runtime
  # identity. The original actual command stays recorded; a separate requested
  # command describes this processing destination. Pure values are recomputed.
  if not receipt.exists():
   for oldpath in [p for d in ('pilot-v1','xml-v2') for p in (BASE/d).rglob('native.receipt.json')]:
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
 def xrow(row):return np.array([row['state'][key] for key in STATE])
 def bounds(x):
  r=phase.q2_bounds(sm.Medium(*x[:6]),x[6],x[7]);return jnp.stack((r.low,r.high))
 vector=jax.jit(jax.vmap(bounds));derivative=jax.jit(jax.vmap(jax.jacfwd(bounds)))
 results=[];baseline=None
 for table in ('Default','SuSA'):
  for param in (False,True):
   name=f'{table}-param{param}';settings={'FermiMomentumTable':table,'RFG-UseParametrization':int(param)}
   with slot('Smith-Moniz Q2 overlap values '+name):
    assert all(sha(p)==v for p,v in identity['files'].items());meta,rows=native(name,cases,settings);x=np.stack([xrow(row) for row in rows]);expected=np.array([row['bounds'] for row in rows]);actual=np.asarray(vector(x));assert np.isfinite(actual).all()
    normalizer=np.maximum(abs(expected),1.);err=float(np.max(abs(actual-expected)/normalizer));assert err<identity['value_gate'],err
    states=[phase.q2_bounds(sm.Medium(*xx[:6]),xx[6],xx[7]) for xx in x];assert all(bool(r.valid) for r in states)
    result={'profile':name,'points':len(rows),'maximum_scaled_value':err,'empty':sum(bool(r.empty) for r in states),'ties':sum(bool(r.tie) for r in states),'native':expected.tolist(),'pure':actual.tolist()};save(out/name/'comparison.json',result);results.append(result)
    if table=='Default' and not param:baseline=[row for row in rows if row['a']==12]
   time.sleep(2)
 selected=[[r['a'],r['z'],r['probe'],r['state']['energy'],r['q2']] for r in baseline];x=np.stack([xrow(r) for r in baseline]);expected=np.array([r['bounds'] for r in baseline]);normalizer=np.maximum(abs(expected),1.)
 pure_path=out/'pure-derivatives.json'
 topology=[native_topology(row) for row in baseline]
 save(out/'nominal-topology.json',{'labels':topology,'allowance':'Independent native CM recomputation512eps; native equation root residual128eps*max(1,E); ambiguous endpoints reject'})
 with slot('Smith-Moniz Q2 overlap all8 moving-input derivatives'):
  if pure_path.exists():pure=read(pure_path);assert pure['source_identity']==sha(out/'identity.json')
  else:
   jac=np.asarray(derivative(x));assert np.isfinite(jac).all();pure={'source_identity':sha(out/'identity.json'),'x':x.tolist(),'value':np.asarray(vector(x)).tolist(),'jacobian':jac.tolist()};save(pure_path,pure)
  assert np.array_equal(np.asarray(pure['x']),x);jac=np.asarray(pure['jacobian'])
 time.sleep(2)
 # Direct scalar fixture hooks exercise every bound input; actual XML table and
 # removal overrides are separate native configurations below.
 coordinates=list(STATE)+['XML:kf_p','XML:kf_n','XML:binding'];checks=[]
 for i,key in enumerate(coordinates):
  complete=out/f'coordinate-{i:02d}.json'
  if complete.exists():
   r=read(complete);assert r['source_identity']==sha(out/'identity.json') and all(sha(p)==v for p,v in r['files'].items());checks.extend(r['checks']);continue
  index=STATE.index(key) if key in STATE else 8 if key=='q2' else 4 if key.startswith('XML:kf') else 5
  if key=='XML:binding':assert np.all(x[:,5]==x[0,5]),'One native per-Z C12 removal center required'
  scale=float(max(np.max(abs(x[:,index])),.01));records=[];paths=[]
  with slot(f'Smith-Moniz Q2 overlap coordinate {i+1}/{len(coordinates)} {key}'):
   assert all(sha(p)==v for p,v in identity['files'].items())
   for fraction in (identity['energy_steps'] if key=='energy' else identity['target_and_residual_mass_steps'] if key in ('target_mass','residual_mass') else identity['steps']):
    h=fraction*scale;pair=[]
    for sign in (-1,1):
     settings={'FermiMomentumTable':'Default','RFG-UseParametrization':0};rows=[row.copy() for row in selected]
     if key=='q2':
      for row in rows:row[4]+=sign*h
     elif key.startswith('XML:kf'):settings['KF@1000060120:'+key[-1]]=.221+sign*h
     elif key=='XML:binding':settings['RFG-NucRemovalE@Pdg=1000060120']=float(x[0,5])+sign*h
     else:settings['Delta:'+key]=sign*h
     label=f'coordinate-{i:02d}-h{fraction:g}-s{sign}';meta,data=native(label,rows,settings);pair.append(np.array([r['bounds'] for r in data]));paths.extend((out/label/n for n in ('request.txt','native.jsonl','native.receipt.json')))
     assert [native_topology(row) for row in data]==topology,('Native finite-difference endpoint topology changed',key,fraction,sign)
     if key.startswith('XML:kf'):
      for r in data:assert r['state']['fermi_momentum']==(.221+sign*h if (r['probe']<0)==(key[-1]=='p') else .221)
     if key=='XML:binding':assert all(r['state']['binding_energy']==float(x[0,5])+sign*h for r in data)
    fd=(pair[1]-pair[0])/(2*h);ad=jac[:,:,index]
    if key.startswith('XML:kf'):ad=ad*np.array([(row['probe']<0)==(key[-1]=='p') for row in baseline])[:,None]
    error=float(np.max(abs(fd-ad)*scale/normalizer));record={'key':key,'step':h,'scaled_error':error,'native_fd':fd.tolist(),'analytic':ad.tolist()};save(out/f'coordinate-{i:02d}-h{fraction:g}-comparison.json',record);assert error<identity['gradient_scaled_gate'],record;records.append(record)
   r={'source_identity':sha(out/'identity.json'),'checks':records,'files':{str(p):sha(p) for p in paths}};save(complete,r);checks.extend(records);save(out/'progress.json',{'completed':i+1,'required':len(coordinates),'maximum_scaled_fd':max(c['scaled_error'] for c in checks)});print({'coordinate':key,'completed':i+1,'max_scaled_fd':max(c['scaled_error'] for c in records)},flush=True)
  time.sleep(2)
 save(out/'summary.json',{'passed':True,'scope':identity['scope'],'native_value_points':sum(r['points'] for r in results),'maximum_scaled_value':max(r['maximum_scaled_value'] for r in results),'empty_intervals':sum(r['empty'] for r in results),'coordinates':len(coordinates),'two_step_checks':len(checks),'maximum_scaled_fd':max(c['scaled_error'] for c in checks),'all_eight_low_level_inputs_checked':True,'actual_selected_XML_table_and_removal_checked':True,'global_phase_space_thresholds_or_totals_qualified':False})
 print('Smith-Moniz Q2 overlap bounds declared pilot complete',flush=True)
if __name__=='__main__':main()
