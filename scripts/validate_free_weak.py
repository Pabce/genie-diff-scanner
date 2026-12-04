#!/usr/bin/env python3
"""Checkpointed native free weak values, XML derivatives and Q² integrals."""
from __future__ import annotations
import argparse,gzip,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.free_weak import (cc_parameter_keys,AHRENS_KEYS,weak_q2_limits,llewellyn_smith_cc,ahrens_nc,ls_cc_form_factors,q2_integral)
ROOT=Path(__file__).resolve().parents[1]
GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))
PROFILES={'CC':('G21_11a_00_000','LwlynSmithQELCCPXSec','Dipole'),'NC':('G18_02a_00_000','AhrensNCELPXSec','Default')}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,obj):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');t.replace(p)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--family',choices=['CC','NC']);ap.add_argument('--nominal-only',action='store_true');args=ap.parse_args()
 if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native XML/PDG overrides')
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);cache=out/'cache';cache.mkdir(exist_ok=True)
 if (out/'summary.json').exists():
  runs=out/'runs';runs.mkdir(exist_ok=True);(runs/f'before-{time.time_ns()}.json').write_bytes((out/'summary.json').read_bytes())
 exe=ROOT/'out/reference/free_weak';paths=[exe,ROOT/'reference/free_weak.cxx',ROOT/'reference/catalogue_json.h']
 paths+=list((GENIE/'src/Physics/QuasiElastic/XSection').glob('*.cxx'))
 paths+=list((GENIE/'config').glob('*FormFactor*.xml'))+list((GENIE/'config').glob('*Lwlyn*.xml'))+list((GENIE/'config').glob('*QELXSec.xml'))
 paths+=[GENIE/p for p in ('config/AhrensNCELPXSec.xml','config/CommonParam.xml','config/G21_11a/CommonParam.xml','config/G18_02a/CommonParam.xml','src/Framework/Conventions/Constants.h','src/Framework/Conventions/Controls.h','src/Framework/Interaction/KPhaseSpace.cxx','src/Framework/Utils/KineUtils.cxx','src/Framework/Algorithm/Algorithm.cxx','src/Framework/Algorithm/Algorithm.icc','data/evgen/catalogues/pdg/genie_pdg_table.txt')]
 paths+=list((GENIE/'lib').glob('*.dylib'))
 pilot=ROOT/'audit/full-port-execution-2026-10-31/elastic/pilot/dipole.jsonl'
 paths += [Path(x) for x in json.loads(pilot.read_text().splitlines()[0])['loaded_images'] if Path(x).is_file()]
 identity={'genie_commit':subprocess.check_output(['git','-C',str(GENIE),'rev-parse','HEAD'],text=True).strip(),'files':{str(p):sha(p) for p in paths if p.is_file()},'version':1}
 if identity['genie_commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':raise RuntimeError('Reference drift')
 identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();atomic(out/'identity.json',identity);atomic(out/f'identity-{identity_hash}.json',identity)
 # Configuration search precedence can add tune-local overrides without
 # changing existing base files. Lock directory membership and dispatcher XML
 # separately before any native checkpoint reuse.
 config_paths=[GENIE/'config/master_config.xml',GENIE/'config/ModelConfiguration.xml',GENIE/'config/EventGeneratorListAssembler.xml']
 for cmc in ('G21_11a','G18_02a'):config_paths+=list((GENIE/'config'/cmc).rglob('*.xml'))
 config_lock={'genie_commit':identity['genie_commit'],'files':{str(p):sha(p) for p in sorted(config_paths) if p.is_file()}}
 lock_path=out/'runtime-config-lock.json'
 if lock_path.exists():
  if json.loads(lock_path.read_text())!=config_lock:raise RuntimeError('Native XML search/configuration drift: use a fresh reference profile directory')
 else:
  dirty=subprocess.check_output(['git','-C',str(GENIE),'status','--porcelain','--','config'],text=True).strip()
  if any(cache.iterdir()) and dirty:raise RuntimeError('Cannot enrich historical identity with dirty config: use a fresh directory')
  atomic(lock_path,config_lock)
 started=time.monotonic();calls=0;seconds=0.
 def native(family,rows,overrides=None,config=None):
  nonlocal calls,seconds
  tune,algorithm,default=PROFILES[family];request=json.loads(json.dumps({'identity':identity_hash,'family':family,'tune':tune,'algorithm':algorithm,'config':config or default,'rows':rows,'overrides':overrides or {}}))
  key=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest();meta=cache/(key+'.json');data=cache/(key+'.json.gz')
  if meta.exists() and data.exists():
   r=json.loads(meta.read_text())
   saved_request=r.get('request')
   if 'request_file' in r:
    request_file=cache/r['request_file']
    if sha(request_file)!=r['request_file_sha256']:raise RuntimeError('Invalid request checkpoint')
    saved_request=json.loads(gzip.decompress(request_file.read_bytes()))
   if saved_request!=request or r['output_sha256']!=sha(data):raise RuntimeError('Invalid checkpoint')
   return json.loads(gzip.decompress(data.read_bytes()))
  inp=cache/(key+'.txt');raw=cache/(key+'.partial.jsonl');log=cache/(key+'.log');inp.write_text(''.join(' '.join(map(str,r))+'\n' for r in rows))
  if raw.exists():raw.rename(cache/(key+f'.incomplete-{time.time_ns()}.jsonl'))
  command=[str(exe),tune,'genie::'+algorithm,config or default,family,str(inp),str(raw)]+[f'{k}={v}' for k,v in sorted((overrides or {}).items())]
  t=time.monotonic()
  with log.open('w') as f:subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
  elapsed=time.monotonic()-t;seconds+=elapsed
  parsed=[json.loads(x) for x in raw.read_text().splitlines()]
  if len(parsed)!=len(rows)+1 or not all(np.isfinite(r['value']) for r in parsed[1:]):raise RuntimeError('Invalid native output')
  tmp=data.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps(parsed).encode(),mtime=0));tmp.replace(data)
  request_file=cache/(key+'.request.json.gz');tmp=request_file.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps(request,sort_keys=True).encode(),mtime=0));tmp.replace(request_file)
  atomic(meta,{'request_file':request_file.name,'request_file_sha256':sha(request_file),'command':command,'elapsed_seconds':elapsed,'output_sha256':sha(data)})
  raw.unlink();inp.unlink();log.unlink();calls+=1
  if calls%10==0:print(f'Free weak progress: {calls} fresh native configs, {time.monotonic()-started:.1f}s',flush=True)
  return parsed
 summaries=[]
 for family in ([args.family] if args.family else ['CC','NC']):
  print(f'Validating free {family}',flush=True)
  pilot_rows=[(2112 if family=='CC' else 2212,14,2.,.2,0)]
  meta=native(family,pilot_rows)[0];masses=meta['masses']
  if family=='CC':
   p={k:float(v['value']) for r in ('elastic_registry','axial_registry','registry') for k,v in meta[r].items() if k in cc_parameter_keys()};keys=cc_parameter_keys()
  else:p={k:float(meta['registry'][k]['value']) for k in AHRENS_KEYS};keys=AHRENS_KEYS
  if set(p)!=set(keys):raise RuntimeError('Incomplete parameter closure')
  def opts(probe,hit):
   if family=='CC':return dict(initial_mass=masses[str(hit)],final_mass=masses[str(2212 if hit==2112 else 2112)],lepton_mass=masses[str(abs(probe)-1)],gf=meta['GF'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min'])
   return dict(mass=masses[str(hit)],gf=meta['GF'],q2_min=meta['q2_min'])
  channels=[(probe,2112 if probe>0 else 2212) for probe in (12,-12,14,-14,16,-16)] if family=='CC' else [(probe,hit) for probe in (12,-12,14,-14,16,-16) for hit in (2212,2112)]
  rows=[];groups=[];bins=[]
  for probe,hit in channels:
   op=opts(probe,hit);mi=op.get('initial_mass',op.get('mass'));mf=op.get('final_mass',mi);ml=op.get('lepton_mass',0.)
   start=len(rows)
   for e in (.05,.5,3.,10.):
    low,high,above=weak_q2_limits(e,mi,mf,ml,q2_min=meta['q2_min']);low,high=float(low),float(high)
    qs=[.05] if not bool(above) else [low*.9,low if low==meta['q2_min'] else low+1e-8*(high-low),low+.17*(high-low),low+.67*(high-low),high*(1-1e-8),high*(1+1e-8)]
    for q in qs:rows.append((hit,probe,e,max(q,0.),0))
   for e in (5.,20.):
    for order in (32,64):
     low,high,_=weak_q2_limits(e,mi,mf,ml,q2_min=meta['q2_min']);low,high=float(low),float(high)
     x,w=np.polynomial.legendre.leggauss(order);log_width=np.log(high/low);q=low*np.exp(.5*log_width*(x+1));weights=.5*log_width*w*q;bstart=len(rows)
     rows.extend((hit,probe,e,float(v),0) for v in q)
     bins.append({'probe':probe,'hit':hit,'energy':e,'coordinate':'log_q2','order':order,'start':bstart,'stop':len(rows),'weights':weights.tolist()})
   groups.append((probe,hit,start,len(rows),op))
  reference=native(family,rows);ref=np.asarray([r['value'] for r in reference[1:]])
  def evaluate(par):
   values=[]
   for probe,hit,first,last,op in groups:
    es=jnp.array([r[2] for r in rows[first:last]]);qs=jnp.array([r[3] for r in rows[first:last]])
    fn=llewellyn_smith_cc if family=='CC' else ahrens_nc
    values.append(fn(par,es,qs,probe_pdg=probe,hit_pdg=hit,**op))
   return jnp.concatenate(values)
  fn=jax.jit(evaluate);pred=np.asarray(fn(p));np.testing.assert_allclose(pred,ref,rtol=2e-10,atol=1e-24,err_msg=family)
  if family=='CC':
   for probe,hit,first,last,op in groups:
    qs=jnp.array([r[3] for r in rows[first:last]]);es=jnp.array([r[2] for r in rows[first:last]])
    ffs=ls_cc_form_factors(p,qs,op['initial_mass'],energy=es,pion_mass=op['pion_mass'])
    np.testing.assert_allclose(ffs,[r['form_factors'] for r in reference[first+1:last+1]],rtol=3e-12,atol=1e-13)
  native_integrals=np.array([np.dot(b['weights'],ref[b['start']:b['stop']]) for b in bins])
  standalone_integrals=np.array([np.dot(b['weights'],pred[b['start']:b['stop']]) for b in bins])
  np.testing.assert_allclose(standalone_integrals,native_integrals,rtol=2e-11,atol=1e-24)
  value_refinement=float(np.max(abs(standalone_integrals[::2]-standalone_integrals[1::2])/np.maximum(abs(standalone_integrals[1::2]),1e-18)))
  assert value_refinement<2e-6,(family,'integral refinement',value_refinement)
  derivatives=[]
  if not args.nominal_only:
   jac=jax.jacfwd(fn)(p)
   for key in keys:
    scale=max(abs(p[key]),1.);ad=np.asarray(jac[key]);den=np.maximum(abs(ref),1e-18);sensitivity=np.max(abs(ad)/np.maximum(abs(pred),1e-14));fd_scale=min(scale,1/max(sensitivity,1e-30));errors=[];integral_errors=[];steps=[]
    for relstep in (1e-5,3e-6):
     h=fd_scale*relstep;steps.append(h);pair=[]
     for sign in (-1,1):
      ref2=np.asarray([r['value'] for r in native(family,rows,{key:p[key]+sign*h})[1:]])
      np.testing.assert_allclose(fn(dict(p,**{key:p[key]+sign*h})),ref2,rtol=2e-10,atol=1e-24,err_msg=family+':'+key+' value')
      pair.append(ref2)
     fd=(pair[1]-pair[0])/(2*h);error=float(np.max(abs((fd-ad)*scale)/den));assert error<3e-5,(family,key,error);errors.append(error)
     adi=np.array([np.dot(b['weights'],ad[b['start']:b['stop']]) for b in bins]);fdi=np.array([np.dot(b['weights'],fd[b['start']:b['stop']]) for b in bins]);error_i=float(np.max(abs((adi-fdi)*scale)/np.maximum(abs(native_integrals),1e-18)));assert error_i<2e-6,(family,key,error_i);integral_errors.append(error_i)
    adi=np.array([np.dot(b['weights'],ad[b['start']:b['stop']]) for b in bins])
    derivative_refinement=float(np.max(abs((adi[::2]-adi[1::2])*scale)/np.maximum(abs(native_integrals[1::2]),1e-18)))
    assert derivative_refinement<2e-5,(family,key,'derivative refinement',derivative_refinement)
    derivatives.append({'key':key,'absolute_steps':steps,'max_integral_refinement_scaled_over_value':derivative_refinement,'max_point_scaled_error_over_value':errors,'max_integral_scaled_error_over_value':integral_errors})
  # Native totals are a distinct contract, particularly LS/NewQELXSec.
  totals=[]
  if not args.nominal_only:
   for probe,hit in channels:
    e=5.;rr=native(family,[(hit,probe,e,.2,1)])[-1]['value'];op=opts(probe,hit)
    quad=float(q2_integral('LlewellynSmithCC' if family=='CC' else 'AhrensNC',p,e,probe_pdg=probe,hit_pdg=hit,order=128,**op))
    totals.append({'probe':probe,'hit':hit,'energy':e,'native_Integral':rr,'native_Q2_density_integral':quad,'relative_difference':(quad-rr)/max(abs(rr),1e-30),'disposition':'distinct_native_full_differential_contract' if family=='CC' else 'native_Q2_total_comparison'})
  inactive_checks=[]
  inactive_keys=('CKM-Vcd','CKM-Vcs','CKM-Vud','CKM-Vus','IntegralNuclearInfluenceCutoffEnergy','QEL-NC-XSecScale','FermiConstant','FineStructureConstant','SU3-D','SU3-F','WeinbergAngle','QEL-Mv') if family=='CC' else ('FermiConstant','FineStructureConstant')
  if not args.nominal_only:
   for key in inactive_keys:
    sources=[r[key] for name in ('registry','ff_registry','axial_registry') if key in (r:=meta.get(name,{}))]
    if not sources:raise RuntimeError('Missing expected inactive XML entry '+key)
    nominal=float(sources[0]['value']);changed=nominal*1.17+.00001
    values=np.array([r['value'] for r in native(family,rows,{key:changed})[1:]])
    np.testing.assert_array_equal(values,ref,err_msg=family+' source-proven inactive '+key)
    inactive_checks.append({'key':key,'nominal':nominal,'override':changed,'status':'inactive_in_this_natural_Q2_profile','all_native_values_identical':True})
  native_total_derivatives=[]
  if family=='NC' and not args.nominal_only:
   total_rows=[(hit,probe,5.,.2,1) for probe,hit in channels]
   native_total_values=np.array([r['native_Integral'] for r in totals])
   def total_function(par):
    return jnp.stack([q2_integral('AhrensNC',par,5.,probe_pdg=probe,hit_pdg=hit,order=96,**opts(probe,hit)) for probe,hit in channels])
   total_fn=jax.jit(total_function);total_jac=jax.jacfwd(total_fn)(p)
   for key in keys:
    scale=max(abs(p[key]),1.);errors=[]
    for relstep in (1e-5,3e-6):
     h=relstep*scale;pair=[]
     for sign in (-1,1):
      perturbed=dict(p,**{key:p[key]+sign*h});native_values=np.array([r['value'] for r in native(family,total_rows,{key:perturbed[key]})[1:]])
      np.testing.assert_allclose(total_fn(perturbed),native_values,rtol=2e-7,atol=1e-24)
      pair.append(native_values)
     fd=(pair[1]-pair[0])/(2*h);err=float(np.max(abs((fd-np.asarray(total_jac[key]))*scale)/np.maximum(abs(native_total_values),1e-18)))
     assert err<2e-6,(key,'native Integral FD',err);errors.append(err)
    native_total_derivatives.append({'key':key,'relative_steps':[1e-5,3e-6],'max_scaled_error_over_value':errors})
  compact_bins=[{k:v for k,v in b.items() if k not in ('weights','start','stop')}|{'native':float(native_integrals[i]),'standalone':float(standalone_integrals[i])} for i,b in enumerate(bins)]
  summaries.append({'family':family,'profile':PROFILES[family],'parameters':p,'point_count':len(rows),'max_absolute_value_error':float(np.max(abs(pred-ref))),'max_relative_value_error':float(np.max(abs(pred-ref)/np.maximum(abs(ref),1e-18))),'xml_derivatives':derivatives,'bins':compact_bins,'native_totals':totals,'native_total_xml_derivatives':native_total_derivatives,'inactive_xml_checks':inactive_checks,'max_integral_value_refinement':value_refinement,'qualification':'sampled_values_only' if args.nominal_only else 'sampled_values_xml_gradients_and_Q2_integrals','native_metadata':meta})
  atomic(out/'summary.json',{'identity_hash':identity_hash,'models':summaries,'complete':False})
 atomic(out/'summary.json',{'identity_hash':identity_hash,'models':summaries,'complete':True,'elapsed_seconds':time.monotonic()-started,'fresh_native_seconds':seconds,'fresh_native_calls':calls,'standalone_source_hashes':{str(p):sha(p) for p in (ROOT/'src/genie_diff_scanner/models/free_weak.py',ROOT/'src/genie_diff_scanner/models/elastic_form_factors.py',Path(__file__))},'jax_version':jax.__version__})
 print(f'Free weak finished {len(summaries)} profiles in {time.monotonic()-started:.1f}s',flush=True)
if __name__=='__main__':main()
