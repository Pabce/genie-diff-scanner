#!/usr/bin/env python3
"""Checkpointed finite-bin value pilot against independently projected native XSec."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz as sm,nuclear_smith_moniz_integrals as integral,nuclear_smith_moniz_projection as projection
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.core.contracts import Status
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz-integrals'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 prior=read(BASE.parent/'nuclear-smith-moniz/pilot-v2/identity.json');external=prior['external'];assert all(sha(p)==v for p,v in external.items());verify_xml_namespace(GENIE/'config',external)
 build_path=ROOT/'out/reference/nuclear-smith-moniz-integrals-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_smith_moniz_integrals';assert sha(binary)==build['binary_sha256'] and all(sha(p)==v for p,v in build['sources'].items())
 sources=[Path(__file__),build_path,ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz_integrals.py',ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz.py',ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz_projection.py',ROOT/'src/genie_diff_scanner/models/free_weak.py',ROOT/'src/genie_diff_scanner/models/elastic_form_factors.py',ROOT/'src/genie_diff_scanner/models/nuclear_general.py',ROOT/'src/genie_diff_scanner/numerics/moving_boundary.py',ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'scripts/validate_nuclear_smith_moniz.py',ROOT/'scripts/validate_nuclear_histogram_quadrature.py']
 identity=dict(files={str(p):sha(p) for p in sources},external=external,build=build,cases=[[12,6,p,8.,.3,.6] for p in (12,-12,14,-14,16,-16)],orders=[8,12],momentum_order=96,native_value_relative_gate=3e-10,rule_relative_gate=3e-7,scope='Regular complete-transfer finite-Q2 bin only; independent native2D projection, no owning native Integral or full total')
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 records=[]
 for order in identity['orders']:
  for case in identity['cases']:
   name=f'probe{case[2]}-order{order}';folder=out/name;folder.mkdir(exist_ok=True);done=folder/'comparison.json'
   if done.exists():
    record=read(done);assert all(sha(p)==v for p,v in record['files'].items());records.append(record);continue
   with slot('Smith-Moniz finite-bin native '+name):
    assert all(sha(p)==v for p,v in identity['files'].items())
    request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'native.receipt.json';content=' '.join(map(str,case+[order,order]))+'\n'
    if request.exists():assert request.read_text()==content
    else:request.write_text(content)
    command=[str(binary),str(request),str(output),'FermiMomentumTable=SuSA','RFG-UseParametrization=0']
    if receipt.exists():
     r=read(receipt);assert r['command']==command and r['request_sha256']==sha(request) and r['output_sha256']==sha(output);assert all(sha(p)==v for p,v in r['images'].items())
    else:
     assert not output.exists();start=time.monotonic()
     with (folder/'native.log').open('w') as log:run=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT)
     assert run.returncode==0,'Native failure preserved';meta=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}))
    meta,row=[json.loads(s) for s in output.read_text().splitlines()];assert meta['fermi_table_name']=='SuSA' and meta['table_fallback_allowed'] is False
    assert str(meta['utility_registry']['RFG-UseParametrization']['value']).lower() in ('0','false')
    assert [row[k] for k in ('a','z','probe','energy','qlo','qhi')]==case and row['valid_process'] and not row['owning_native_integral']
   time.sleep(2)
   parameters={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in meta[group].items() if k in sm.PARAMETER_KEYS};assert set(parameters)==set(sm.PARAMETER_KEYS)
   constants=sm.Constants(*(meta[k] for k in sm.Constants._fields));target=Target(row['a'],row['z'],row['probe']>0);spec=sm.Spec(target,row['probe'])
   medium=sm.Medium(*(row[k] for k in ('initial_mass','final_mass','target_mass','lepton_mass','resolved_fermi_momentum','resolved_binding_energy')))
   with slot('Smith-Moniz finite-bin pure '+name):
    g=integral.geometry(medium,row['residual_mass'],row['energy'],row['qlo'],row['qhi']);assert bool(g.valid) and bool(g.supported) and not bool(g.tie)
    keys=tuple(parameters);v=jnp.asarray([parameters[k] for k in keys]);m=jnp.asarray(medium)
    evaluate=jax.jit(lambda p,state:integral.integral(dict(zip(keys,p)),sm.Medium(*state),spec,row['energy'],row['residual_mass'],row['qlo'],row['qhi'],constants=constants,q_order=order,nu_order=order,momentum_order=96))
    result=evaluate(v,m);value=float(result.total);assert int(result.value_status[0])==Status.OK and int(result.gradient_status[0])==Status.UNQUALIFIED and np.isnan(float(result.errors[0]))
    nodes=np.asarray(row['nodes']);native_sum=float(nodes[:,2]@nodes[:,3]);assert abs(native_sum-row['value'])<=5e-15*abs(row['value'])
    pure_nodes=np.asarray(jax.jit(lambda p,state:projection.density(dict(zip(keys,p)),sm.Medium(*state),spec,row['energy'],jnp.asarray(nodes[:,0]),jnp.asarray(nodes[:,1]),constants=constants,order=96).values[0])(v,m))
    node_error=float(np.max(abs(pure_nodes-nodes[:,3])/np.maximum(abs(nodes[:,3]),1e-28)));error=abs(value-row['value'])/abs(row['value']);assert error<identity['native_value_relative_gate'] and node_error<identity['native_value_relative_gate'],(error,node_error)
    np.savez_compressed(folder/'nodes.npz',native=nodes,pure=pure_nodes)
    record=dict(name=name,probe=row['probe'],order=order,native=row['value'],pure=value,relative_error=error,node_relative_error=node_error,gradient_qualified=False,files={str(p):sha(p) for p in (request,output,receipt,folder/'nodes.npz')});save(done,record);records.append(record);save(out/'progress.json',dict(completed=len(records),required=12));print(record,flush=True)
   time.sleep(2)
 refinements=[]
 for probe in (12,-12,14,-14,16,-16):
  a,b=[r for r in records if r['probe']==probe];err=abs(a['pure']-b['pure'])/abs(b['pure']);refinements.append(dict(probe=probe,relative=err))
 save(out/'refinement.json',refinements);assert max(r['relative'] for r in refinements)<identity['rule_relative_gate'],refinements
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],cases=12,maximum_native_relative=max(r['relative_error'] for r in records),maximum_node_relative=max(r['node_relative_error'] for r in records),maximum_rule_relative=max(r['relative'] for r in refinements),gradient_or_full_total_qualified=False))
if __name__=='__main__':main()
