#!/usr/bin/env python3
"""Bounded public native Q2-limit value pilot, not total/threshold qualification."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz as sm,nuclear_smith_moniz_q2 as model
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz-q2'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
STATE=('initial_mass','final_mass','target_mass','lepton_mass','fermi_momentum','binding_energy','residual_mass','energy')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 external=read(BASE.parent/'nuclear-smith-moniz/pilot-v2/identity.json')['external'];verify_xml_namespace(GENIE/'config',external);assert all(sha(p)==v for p,v in external.items())
 build_path=ROOT/'out/reference/nuclear-smith-moniz-q2-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_smith_moniz_q2';assert sha(binary)==build['binary_sha256'] and all(sha(p)==v for p,v in build['sources'].items())
 sources=[Path(__file__),build_path,ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz_q2.py',ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz.py',ROOT/'scripts/validate_nuclear_histogram_quadrature.py',ROOT/'scripts/validate_nuclear_smith_moniz.py',GENIE/'src/Physics/QuasiElastic/XSection/SmithMonizUtils.cxx',GENIE/'src/Physics/QuasiElastic/XSection/SmithMonizUtils.h']
 cases=[[a,z,p,e,.5] for a,z in ((4,2),(12,6),(208,82)) for p in (12,-12,14,-14,16,-16) for e in (8.,20.)]
 identity={'files':{str(p):sha(p) for p in sources},'external':external,'build':build,'cases':cases,'jax':jax.__version__,'value_gate':3e-8,'scope':'Public Q2-limit value pilot, three nuclei/six flavors/four table-parametrization selectors/E8,20; native threshold recorded but not ported or qualified; no derivative/total acceptance'}
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 def evaluate(x):
  r=model.q2_bounds(sm.Medium(*x[:6]),x[6],x[7]);return jnp.stack((r.low,r.high)),r.valid,r.empty,r.tie,r.native_no_overlap
 evaluate=jax.jit(jax.vmap(evaluate));results=[]
 for table in ('Default','SuSA'):
  for param in (False,True):
   name=f'{table}-param{param}';folder=out/name;folder.mkdir(exist_ok=True);request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'native.receipt.json';summary=folder/'summary.json'
   if summary.exists():
    result=read(summary);assert all(sha(p)==v for p,v in result['files'].items());results.append(result);continue
   content=''.join(' '.join(map(str,row))+'\n' for row in cases)
   if request.exists():assert request.read_text()==content
   else:request.write_text(content)
   command=[str(binary),str(request),str(output),f'FermiMomentumTable={table}',f'RFG-UseParametrization={int(param)}']
   with slot('Smith-Moniz Q2 public values '+name):
    assert all(sha(p)==v for p,v in identity['files'].items())
    if receipt.exists():
     rec=read(receipt);assert rec['command']==command and rec['request_sha256']==sha(request) and rec['output_sha256']==sha(output);assert all(sha(p)==v for p,v in rec['images'].items())
    else:
     assert not output.exists();start=time.monotonic()
     with (folder/'native.log').open('w') as log:p=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT)
     assert p.returncode==0,'Native public utility failed; retained output';meta=json.loads(output.read_text().splitlines()[0]);save(receipt,{'command':command,'request_sha256':sha(request),'output_sha256':sha(output),'seconds':time.monotonic()-start,'images':{p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}})
    meta,*rows=[json.loads(line) for line in output.read_text().splitlines()];assert len(rows)==len(cases) and meta['fermi_table_name']==table and meta['table_fallback_allowed'] is False
    assert (str(meta['utility_registry']['RFG-UseParametrization']['value']).lower() in ('1','true'))==param
    for case,row in zip(cases,rows):
     assert [row[k] for k in ('a','z','probe','q2')]==[case[0],case[1],case[2],case[4]] and row['state']['energy']==case[3] and row['state']==row['state_before'] and row['valid_process']
    x=np.array([[r['state'][key] for key in STATE] for r in rows]);native=np.array([r['bounds'] for r in rows]);value,valid,empty,tie,no_overlap=evaluate(x);value=np.asarray(value)
    assert np.asarray(valid).all() and np.isfinite(value).all() and not np.asarray(no_overlap).any()
    error=abs(value-native)/np.maximum(abs(native),1.);worst=np.unravel_index(error.argmax(),error.shape);result={'profile':name,'native_points':len(rows),'maximum_scaled_value':float(error.max()),'worst_case':cases[worst[0]],'worst_bound':int(worst[1]),'native':native.tolist(),'pure':value.tolist(),'empty':np.asarray(empty).tolist(),'ties':np.asarray(tie).tolist(),'native_gap1_endpoints':[r['gap1_endpoints'] for r in rows],'native_gap2_endpoints':[r['gap2_endpoints'] for r in rows],'files':{str(p):sha(p) for p in (request,output,receipt)}}
    save(folder/'comparison.json',result);assert error.max()<identity['value_gate'],result;save(summary,result);results.append(result);print({'profile':name,'native_points':len(rows),'maximum_scaled_value':float(error.max())},flush=True)
   time.sleep(2)
 save(out/'summary.json',{'passed':True,'pilot_only':True,'scope':identity['scope'],'native_points':sum(r['native_points'] for r in results),'maximum_scaled_value':max(r['maximum_scaled_value'] for r in results),'native_root_residuals_recorded':True,'gradient_acceptance':False,'threshold_or_total_acceptance':False})
if __name__=='__main__':main()
