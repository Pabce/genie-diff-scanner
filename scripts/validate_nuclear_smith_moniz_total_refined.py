#!/usr/bin/env python3
"""Endpoint-partitioned full-total pilot; independent native outer refinement."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz as sm,nuclear_smith_moniz_total as model,nuclear_smith_moniz_projection as projection
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.core.contracts import Status
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz-total'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 prior=read(BASE.parent/'nuclear-smith-moniz/pilot-v2/identity.json');external=prior['external'];assert all(sha(p)==h for p,h in external.items());verify_xml_namespace(GENIE/'config',external)
 build_path=ROOT/'out/reference/nuclear-smith-moniz-total-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_smith_moniz_total';assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
 sources=[Path(__file__),build_path]+[ROOT/'src/genie_diff_scanner/models'/p for p in ('nuclear_smith_moniz_total.py','nuclear_smith_moniz_total_geometry.py','nuclear_smith_moniz_inner_geometry.py','nuclear_smith_moniz_endpoint_geometry.py','nuclear_smith_moniz_threshold.py','nuclear_smith_moniz_q2.py','nuclear_smith_moniz_phase.py','nuclear_smith_moniz.py','nuclear_smith_moniz_projection.py','res_mk_panels.py','free_weak.py','elastic_form_factors.py','nuclear_general.py')]+[ROOT/'src/genie_diff_scanner/numerics/moving_boundary.py',ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'scripts/validate_nuclear_smith_moniz.py',ROOT/'scripts/validate_nuclear_histogram_quadrature.py']
 identity=dict(files={str(p):sha(p) for p in sources},external=external,build=build,cases=[[12,6,p,8.] for p in (14,-14)],rules=[dict(q=8,nu=16,native_q=64,native_nu=16),dict(q=16,nu=24,native_q=128,native_nu=24),dict(q=24,nu=32,native_q=256,native_nu=32)],momentum_order=96,node_gate=3e-10,refinement_gate=3e-7,agreement_gate=3e-7,scope='Developing endpoint-partitioned complete regular C12 E8 muon-sign total; pure equation Q2 boundaries vs linked native default Q2 utility; independently unsplit outer native rule; no gradient or default adaptive total claim')
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 ident=sha(out/'identity.json');records=[]
 for j,rule in enumerate(identity['rules']):
  for case in identity['cases']:
   name=f'probe{case[2]}-rule{j}';folder=out/name;folder.mkdir(exist_ok=True);done=folder/'comparison.json'
   if done.exists():
    r=read(done);assert r['identity']==ident and all(sha(p)==h for p,h in r['files'].items());records.append(r);continue
   request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'native.receipt.json';content=' '.join(map(str,case+[1,rule['native_q'],rule['native_nu']]))+'\n'
   if request.exists():assert request.read_text()==content
   else:request.write_text(content)
   command=[str(binary),str(request),str(output),'FermiMomentumTable=SuSA','RFG-UseParametrization=0']
   with slot('Smith-Moniz complete native projection '+name):
    assert all(sha(p)==h for p,h in identity['files'].items())
    if receipt.exists():
     r=read(receipt);assert r['command']==command and sha(request)==r['request_sha256'] and sha(output)==r['output_sha256'];assert all(sha(p)==h for p,h in r['images'].items())
    else:
     assert not output.exists()
     previous=BASE/'pilot-v1'/f'probe{case[2]}-rule2'
     if j==0:
      original=read(previous/'native.receipt.json');previous_request=previous/'request.txt';previous_output=previous/'native.jsonl'
      assert previous_request.read_text()==content and sha(previous_request)==original['request_sha256'] and sha(previous_output)==original['output_sha256']
      assert original['command'][0]==str(binary) and original['command'][3:]==command[3:] and all(sha(p)==h for p,h in original['images'].items())
      original_identity=read(BASE/'pilot-v1/identity.json');assert original_identity['build']==build
      temporary=output.with_suffix('.tmp');temporary.write_bytes(previous_output.read_bytes());temporary.replace(output)
      save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=0.,images=original['images'],native_new=False,reused_files={str(p):sha(p) for p in (previous_request,previous_output,previous/'native.receipt.json',BASE/'pilot-v1/identity.json')}))
      (folder/'native.log').write_text('Reused hash-verified unchanged native64/16 output from initial pilot. No native process.\n')
     else:
      start=time.monotonic()
      with (folder/'native.log').open('w') as log:run=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=240)
      run.check_returncode();meta=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()},native_new=True))
    meta,row=map(json.loads,output.read_text().splitlines());assert [row[k] for k in ('a','z','probe','energy')]==case and row['mode']==1 and row['valid_process'] and not row['owning_native_integral'];assert meta['fermi_table_name']=='SuSA' and not meta['table_fallback_allowed'] and not meta['utility_registry']['RFG-UseParametrization']['value']
   time.sleep(2)
   parameters={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in meta[group].items() if k in sm.PARAMETER_KEYS};assert set(parameters)==set(sm.PARAMETER_KEYS)
   keys=tuple(parameters);v=jnp.array(list(parameters.values()));constants=sm.Constants(*(meta[k] for k in sm.Constants._fields));medium=sm.Medium(*(row[k] for k in ('initial_mass','final_mass','target_mass','lepton_mass','resolved_fermi_momentum','resolved_binding_energy')));spec=sm.Spec(Target(row['a'],row['z'],row['probe']>0),row['probe']);m=jnp.asarray(medium)
   with slot('Smith-Moniz complete pure/native-node comparison '+name):
    start=time.monotonic();fn=jax.jit(lambda p,state:model.integral(dict(zip(keys,p)),sm.Medium(*state),spec,row['energy'],row['residual_mass'],constants=constants,q_order=rule['q'],nu_order=rule['nu'],momentum_order=96));result=fn(v,m);status=int(result.value_status[0]);value=float(result.values[0]);save(folder/'pure.json',dict(value=value,status=status,gradient_status=int(result.gradient_status[0]),seconds=time.monotonic()-start));assert status==Status.OK and np.isfinite(value),'Pure unsupported or invalid geometry preserved'
    nodes=np.asarray(row['nodes']);assert abs(nodes[:,2]@nodes[:,3]-row['value'])/abs(row['value'])<5e-14
    point=jax.jit(lambda q,nu:projection.density(parameters,medium,spec,row['energy'],q,nu,constants=constants,order=96).values[0]);pure_nodes=[]
    for begin in range(0,len(nodes),512):
     block=nodes[begin:begin+512];count=len(block);padded=np.pad(block,((0,512-count),(0,0)),mode='edge');pure_nodes.extend(np.asarray(point(jnp.asarray(padded[:,0]),jnp.asarray(padded[:,1])))[:count].tolist())
    pure_nodes=np.asarray(pure_nodes);node_error=float(np.max(abs(pure_nodes-nodes[:,3])/np.maximum(abs(nodes[:,3]),1e-28)));np.savez_compressed(folder/'nodes.npz',native=nodes,pure=pure_nodes);assert node_error<identity['node_gate'],node_error
    r=dict(identity=ident,name=name,probe=row['probe'],rule=j,pure=value,native=row['value'],native_q2_limits=row['native_q2_limits'],node_relative=node_error,total_relative=abs(value-row['value'])/abs(row['value']),files={str(p):sha(p) for p in (request,output,receipt,folder/'pure.json',folder/'nodes.npz')});save(done,r);records.append(r);save(out/'progress.json',dict(completed=len(records),required=6));print({k:v for k,v in r.items() if k!='files'},flush=True)
   time.sleep(2)
 checks=[]
 for probe in (14,-14):
  rows=sorted((r for r in records if r['probe']==probe),key=lambda r:r['rule']);a,b=rows[-2:];checks.append(dict(probe=probe,pure_refinement=abs(a['pure']-b['pure'])/abs(b['pure']),native_refinement=abs(a['native']-b['native'])/abs(b['native']),agreement=b['total_relative']))
 passed=all(r['pure_refinement']<identity['refinement_gate'] and r['native_refinement']<identity['refinement_gate'] and r['agreement']<identity['agreement_gate'] for r in checks)
 save(out/'summary.json',dict(passed=passed,completed=True,scope=identity['scope'],checks=checks,maximum_node_relative=max(r['node_relative'] for r in records),gradient_or_total_promotion=False));print({'completed':True,'numerical_value_gate_passed':passed,'checks':checks},flush=True)
if __name__=='__main__':main()
