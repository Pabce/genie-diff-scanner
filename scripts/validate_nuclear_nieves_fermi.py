#!/usr/bin/env python3
"""Bounded native provider/table value pilot, with independent readbacks."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_fermi as model
from genie_diff_scanner.models.nuclear_general import Target
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-fermi'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
FIELDS=('density','central_density','kf_initial','kf_final','symmetric_kf')


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 external=read(BASE.parent/'nuclear-nieves/coulomb-pilot-v1/identity.json')['external'];assert all(sha(p)==h for p,h in external.items());verify_xml_namespace(GENIE/'config',external)
 build_path=ROOT/'out/reference/nuclear-nieves-fermi-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_nieves_fermi';assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
 files=[Path(__file__),build_path]+[ROOT/'src/genie_diff_scanner/models'/p for p in ('nuclear_nieves_fermi.py','nuclear_general.py','nuclear_nieves_rpa.py','nuclear_nieves_tensor.py')]+[ROOT/'scripts/validate_nuclear_smith_moniz.py',ROOT/'scripts/validate_nuclear_histogram_quadrature.py']
 cases=[[a,z,sign,r,q,dq,.939] for a,z in ((12,6),(14,7),(40,18),(208,82)) for sign in (1,-1) for r in (0.,1.3,5.) for q,dq in ((.06,.35),(.2,.6),(.45,1.))]
 identity=dict(files={str(p):sha(p) for p in files},external=external,build=build,cases=cases,profiles=[['LFG','Default'],['LFG','SuSA'],['BR','Default'],['BR','SuSA']],gate=3e-10,scope='Actual empty-target provider density/table polarization dependency only; no binding, Pauli, cross section, average or gradient qualification')
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json');records=[]
 for provider,table_name in identity['profiles']:
  name=f'{provider}-{table_name}';folder=out/name;folder.mkdir(exist_ok=True);done=folder/'result.json'
  if done.exists():
   r=read(done);assert r['identity']==ident and r['passed'] and all(sha(p)==h for p,h in r['files'].items());records.append(r);continue
  request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'receipt.json';content=''.join(' '.join(map(str,row))+'\n' for row in cases)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  command=[str(binary),str(request),str(output),provider,table_name]
  with slot('Nieves provider/table native '+name):
   assert all(sha(p)==h for p,h in identity['files'].items())
   if receipt.exists():
    r=read(receipt);assert r['command']==command and sha(request)==r['request_sha256'] and sha(output)==r['output_sha256'];assert all(sha(p)==h for p,h in r['images'].items())
   else:
    assert not output.exists();start=time.monotonic()
    with (folder/'native.log').open('w') as log:run=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=120)
    run.check_returncode();meta=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}))
   meta,*rows=[json.loads(line) for line in output.read_text().splitlines()]
   assert len(rows)==len(cases) and meta['lfg_empty_target']==(provider=='LFG') and meta['table_active']==(provider=='BR') and meta['table_name']==table_name and meta['provider_config']=='Default'
   assert meta['provider']==('genie::LocalFGM' if provider=='LFG' else 'genie::FGMBodekRitchie')
   for row,case in zip(rows,cases):assert [row[k] for k in ('a','z','sign','radius','q0','momentum','mass')]==case
  time.sleep(2)
  table={int(k):v for k,v in meta['table_entries'].items()};table_keys=tuple(sorted(table));values=jnp.asarray([table[k] for k in table_keys]);groups=[]
  for a,z in ((12,6),(14,7),(40,18),(208,82)):
   for sign in (1,-1):
    path=folder/f'group-{a}-{sign}.json';array=path.with_suffix('.npz')
    if path.exists():
     group=read(path);assert group['identity']==ident and group['array_sha256']==sha(array) and group['maximum_scaled']<identity['gate'];groups.append(group);continue
    indices=[i for i,r in enumerate(rows) if (r['a'],r['z'],r['sign'])==(a,z,sign)];rr=[rows[i] for i in indices];coords=jnp.asarray([[r[k] for k in ('radius','q0','momentum','mass')] for r in rr]);target=Target(a,z,sign>0)
    def evaluate(v,x):
     portable=dict(zip(table_keys,v))
     def point(c):
      inp=model.resolve(target,c[0],local_branch=provider=='LFG',hbarc=meta['hbarc'],table=portable)
      pol=model.polarization(target,c[0],c[1],c[2],c[3],local_branch=provider=='LFG',hbarc=meta['hbarc'],pion_mass=meta['pion_mass'],is_neutrino=sign>0,table=portable)
      return jnp.concatenate((jnp.asarray(inp[:5]),pol.coefficients,jnp.asarray((pol.imaginary,pol.t0,pol.r00)))),inp.valid&pol.valid,inp.selected_table_key
     return jax.vmap(point)(x)
    with slot(f'Nieves provider/table pure {name} A{a} sign{sign}'):
     assert all(sha(p)==h for p,h in identity['files'].items())
     pure,valid,selected=jax.jit(evaluate)(values,coords);pure=np.asarray(pure);assert np.all(valid)
     native=np.asarray([[r[k] for k in FIELDS]+r['coefficients']+[r[k] for k in ('imaginary','t0','r00')] for r in rr]);error=float(np.max(abs(pure-native)/np.maximum(abs(native),1e-12)))
     np.testing.assert_array_equal(np.asarray(selected),[r['selected_table_key'] for r in rr]);np.savez_compressed(array,pure=pure,native=native,indices=indices)
     group=dict(identity=ident,points=len(rr),maximum_scaled=error,array_sha256=sha(array));save(path,group);assert error<identity['gate'],group;groups.append(group);print(f'{name} A{a} sign{sign}: {len(rr)} native dependencies, max {error:.4g}',flush=True)
    time.sleep(2)
  r=dict(identity=ident,passed=True,profile=name,points=len(rows),maximum_scaled=max(g['maximum_scaled'] for g in groups),files={str(p):sha(p) for p in (request,output,receipt,*sorted(folder.glob('group-*.*')))});save(done,r);records.append(r);save(out/'progress.json',dict(completed=len(records),required=4))
 # The table selector is deliberately inactive in the actual local branch.
 for a,z in ((12,6),(14,7),(40,18),(208,82)):
  for sign in (1,-1):
   left=np.load(out/'LFG-Default'/f'group-{a}-{sign}.npz');right=np.load(out/'LFG-SuSA'/f'group-{a}-{sign}.npz');np.testing.assert_array_equal(left['pure'],right['pure']);np.testing.assert_array_equal(left['native'],right['native'])
 summary=dict(passed=True,scope=identity['scope'],profiles=4,points=sum(r['points'] for r in records),maximum_scaled=max(r['maximum_scaled'] for r in records),local_table_inactive_bitexact=True,gradients_qualified=False)
 save(out/'summary.json',summary);print(summary,flush=True)
if __name__=='__main__':main()
