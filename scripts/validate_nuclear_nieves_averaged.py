#!/usr/bin/env python3
"""Bounded averaged-tensor values; independent native helper, no total claim."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_averaged as model,nuclear_nieves_fermi as fermi,free_weak as weak
from genie_diff_scanner.models.nuclear_general import Target
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-averaged'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 external=read(BASE.parent/'nuclear-nieves/coulomb-pilot-v1/identity.json')['external'];assert all(sha(p)==h for p,h in external.items());verify_xml_namespace(GENIE/'config',external)
 build_path=ROOT/'out/reference/nuclear-nieves-averaged-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_nieves_averaged';assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
 files=[Path(__file__),build_path]+[ROOT/'src/genie_diff_scanner/models'/p for p in ('nuclear_nieves_averaged.py','nuclear_nieves_fermi.py','nuclear_general.py','nuclear_nieves_rpa.py','nuclear_nieves_tensor.py','free_weak.py','elastic_form_factors.py')]+[ROOT/'scripts/validate_nuclear_smith_moniz.py',ROOT/'scripts/validate_nuclear_histogram_quadrature.py']
 cases=[[a,z,sign,1.3,q,dq,.939,4.,.4,.5,np.sqrt(16-.41),2.8,-.3,.2,np.sqrt(2.8**2-.105**2-.13)] for a,z in ((12,6),(40,18)) for sign in (1,-1) for q,dq in ((.005,.05),(.06,.35),(.2,.6),(.45,1.))]
 profiles=[['LFG','Default',False],['LFG','Default',True],['BR','Default',True],['BR','SuSA',True]]
 identity=dict(files={str(p):sha(p) for p in files},external=external,build=build,cases=cases,profiles=profiles,gate=3e-10,scope='Bound-nucleus PrintDebugData=true tensor dependency with explicit synthetic k/l and q transfer; actual provider/RPA/table; no physical density, total, or derivative promotion')
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json');records=[]
 for provider,table_name,do_rpa in profiles:
  name=f'{provider}-{table_name}-RPA{int(do_rpa)}';folder=out/name;folder.mkdir(exist_ok=True);done=folder/'result.json'
  if done.exists():
   r=read(done);assert r['identity']==ident and r['passed'] and all(sha(p)==h for p,h in r['files'].items());records.append(r);continue
  request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'receipt.json';content=''.join(' '.join(map(str,row))+'\n' for row in cases)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  command=[str(binary),str(request),str(output),provider,table_name,str(int(do_rpa))]
  with slot('Nieves averaged tensor native '+name):
   assert all(sha(p)==h for p,h in identity['files'].items())
   if receipt.exists():
    r=read(receipt);assert r['command']==command and sha(request)==r['request_sha256'] and sha(output)==r['output_sha256'];assert all(sha(p)==h for p,h in r['images'].items())
   else:
    assert not output.exists();start=time.monotonic()
    with (folder/'native.log').open('w') as log:run=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=120)
    run.check_returncode();meta=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}))
   meta,*rows=map(json.loads,output.read_text().splitlines())
   assert len(rows)==len(cases) and meta['lfg_empty_target']==(provider=='LFG') and meta['table_name']==table_name and meta['provider_config']=='Default'
   assert meta['print_debug_data'] and not meta['assume_free'] and meta['rpa']==do_rpa and meta['registry']['PrintDebugData']['value'] and meta['registry']['RPA']['value']==do_rpa
   assert meta['provider']==('genie::LocalFGM' if provider=='LFG' else 'genie::FGMBodekRitchie')
   for row,case in zip(rows,cases):assert [row[k] for k in ('a','z','sign','radius','q0','momentum','mass')]+row['neutrino']+row['lepton']==case
  time.sleep(2)
  table={int(k):jnp.asarray(v) for k,v in meta['table_entries'].items()}
  parameters={k:float(v['value']) for group in ('registry','elastic_registry','axial_registry') for k,v in meta[group].items() if k in weak.cc_parameter_keys()};assert set(parameters)==set(weak.cc_parameter_keys())
  groups=[]
  for a,z in ((12,6),(40,18)):
   for sign in (1,-1):
    path=folder/f'group-{a}-{sign}.json';array=path.with_suffix('.npz')
    if path.exists():
     group=read(path);assert group['identity']==ident and group['array_sha256']==sha(array) and group['maximum_scaled']<identity['gate'];groups.append(group);continue
    indices=[i for i,r in enumerate(rows) if (r['a'],r['z'],r['sign'])==(a,z,sign)];rr=[rows[i] for i in indices];target=Target(a,z,sign>0)
    coords=jnp.asarray([[r['q0'],r['momentum'],r['mass'],r['radius'],r['initial_ff_mass']]+r['neutrino']+r['lepton'] for r in rr])
    def point(x):
     q,dq,m,radius,mi=x[:5];pol=fermi.polarization(target,radius,q,dq,m,local_branch=provider=='LFG',hbarc=meta['hbarc'],pion_mass=meta['pion_mass'],is_neutrino=sign>0,table=table)
     ff=weak.ls_cc_form_factors(parameters,dq*dq-q*q,mi,pion_mass=meta['pion_mass'])
     result=model.contraction(x[5:9],x[9:13],q,dq,m,ff,pol.t0,pol.r00,probe_sign=sign,polarization=pol.coefficients if do_rpa else jnp.ones(3))
     return jnp.where(pol.imaginary>meta['native_small'],0.,result.value),result.valid&pol.valid,ff
    with slot(f'Nieves averaged tensor pure {name} A{a} sign{sign}'):
     assert all(sha(p)==h for p,h in identity['files'].items());pure,valid,ff=jax.jit(jax.vmap(point))(coords);pure=np.asarray(pure);assert np.all(valid)
     native=np.asarray([r['value'] for r in rr]);error=float(np.max(abs(pure-native)/np.maximum(abs(native),1e-12)))
     ff_error=float(np.max(abs(np.asarray(ff)-np.asarray([r['form_factors'] for r in rr]))/np.maximum(abs(np.asarray([r['form_factors'] for r in rr])),1e-12)))
     np.savez_compressed(array,pure=pure,native=native,form_factors=np.asarray(ff),indices=indices);group=dict(identity=ident,points=len(rr),maximum_scaled=error,maximum_ff_scaled=ff_error,array_sha256=sha(array));save(path,group);assert max(error,ff_error)<identity['gate'],group;groups.append(group);print(name,a,sign,group,flush=True)
    time.sleep(2)
  r=dict(identity=ident,passed=True,profile=name,points=len(rows),maximum_scaled=max(g['maximum_scaled'] for g in groups),files={str(p):sha(p) for p in (request,output,receipt,*sorted(folder.glob('group-*.*')),*sorted(folder.glob('*.tensors.txt')))});save(done,r);records.append(r);save(out/'progress.json',dict(completed=len(records),required=len(profiles)))
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],profiles=len(records),points=sum(r['points'] for r in records),maximum_scaled=max(r['maximum_scaled'] for r in records),gradients_qualified=False))
if __name__=='__main__':main()
