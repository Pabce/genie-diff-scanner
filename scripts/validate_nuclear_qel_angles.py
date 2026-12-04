#!/usr/bin/env python3
"""Native beam-COM coordinate/support pilot, with locked cached XML FD bridge."""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_qel_angles as a,nuclear_qel_com as q,nuclear_general as n,free_weak as w
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path);args=ap.parse_args();out=args.output.resolve()
 if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native overrides')
 base=ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-com/points-v3';base_identity=json.loads((base/'identity.json').read_text());binary=ROOT/'out/reference/nuclear_qel_angles';build=json.loads((ROOT/'out/reference/nuclear-qel-angles-build.json').read_text());assert build['source_sha256']==sha(ROOT/'reference/nuclear_qel_angles.cxx') and build['binary_sha256']==sha(binary)
 for p,h in base_identity['xml'].items():assert sha(p)==h
 for p,h in base_identity['pdg'].items():assert sha(p)==h
 sources=[ROOT/f'src/genie_diff_scanner/models/{name}.py' for name in ('nuclear_qel_angles','nuclear_qel_com','nuclear_general','free_weak','free_weak_com','elastic_form_factors')]+[ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'reference/catalogue_json.h',Path(__file__)]
 identity={**base_identity,'build':build,'sources':{**{p:h for p,h in base_identity['sources'].items() if str(GENIE) in p},**{str(p):sha(p) for p in sources}},'scope':'Exact incoming-beam COM coordinates and azimuth support, no angular/nuclear total'}
 for p,h in identity['sources'].items():assert sha(p)==h
 if out.exists():
  if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Fresh output or identical resume required')
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
 if seed:
  old=json.loads((seed/'identity.json').read_text())
  for key in ('build','genie_commit','xml','pdg'):assert old[key]==identity[key]
 source=base/'pauli-1.jsonl';receipt=json.loads((base/'pauli-1.receipt.json').read_text());assert sha(source)==receipt['output_sha256'];assert all(sha(p)==h for p,h in receipt['images'].items())
 records=[json.loads(line) for line in source.read_text().splitlines()];selected=[r for r in records[1:] if r['cosine']==.2];rows=[]
 for r in selected:
  low,high=r['q2_limits']
  for fraction,phi in ((.001,.3),(.01,1.1),(.13,2.5),(.7,.7),(.99,2.8)):
   rows.append([r['probe'],r['a'],r['z'],r['energy'],*r['momentum'],r['removal_input'],r['radius'],low+fraction*(high-low),phi,r['binding_mode']])
  if r['probe']==14 and r['binding_mode']=='UseNuclearModel':
   rows.append([r['probe'],r['a'],r['z'],r['energy'],*r['momentum'],-.1,r['radius'],low+.13*(high-low),1.1,r['binding_mode']])
 request=out/'states.txt';request.write_text(''.join(' '.join(map(str,row))+'\n' for row in rows));checks=[]
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Waiting for native beam-angle lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  for pauli in (0,1):
   path=out/f'pauli-{pauli}.jsonl';rec=out/f'pauli-{pauli}.receipt.json';command=[str(binary),str(request),str(path),str(pauli)]
   if seed and not rec.exists():
    old=json.loads((seed/rec.name).read_text());assert old['request_sha256']==sha(request) and old['output_sha256']==sha(seed/path.name) and old['command'][0]==command[0] and old['command'][3:]==command[3:];assert all(sha(p)==h for p,h in old['images'].items())
    shutil.copyfile(seed/path.name,path);shutil.copyfile(seed/f'pauli-{pauli}.log',out/f'pauli-{pauli}.log');save(rec,{**old,'command':command,'reused_from':str(seed)})
   if rec.exists():
    old=json.loads(rec.read_text());assert old['command']==command and old['request_sha256']==sha(request) and old['output_sha256']==sha(path);assert all(sha(p)==h for p,h in old['images'].items())
   else:
    assert not path.exists(),'Unreceipted output preserved'
    with (out/f'pauli-{pauli}.log').open('w') as log:subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
    header=json.loads(path.read_text().splitlines()[0]);save(rec,dict(command=command,request_sha256=sha(request),output_sha256=sha(path),images={p:sha(p) for p in header['loaded_images'] if Path(p).is_file()}))
   data=[json.loads(line) for line in path.read_text().splitlines()];meta=data[0];params={k:float(v['value']) for name in ('elastic_registry','axial_registry','registry') for k,v in meta[name].items() if k in w.cc_parameter_keys()};groups={}
   for r in data[1:]:groups.setdefault((r['a'],r['z'],r['probe'],r['binding_mode']),[]).append(r)
   for (aa,z,probe,mode),group in groups.items():
    spec=q.Spec(n.Target(aa,z,probe>0),probe,mode,bool(pauli));states=q.State(*(jnp.array([r[name] for r in group]) for name in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')));energies,transfers,phis=(jnp.array([r[name] for r in group]) for name in ('energy','requested_q2','beam_phi'))
    fn=jax.jit(jax.vmap(lambda state,e,t,ph:a.differential(params,state,spec,e,t,ph).total));got=np.array(fn(states,energies,transfers,phis));native=np.array([r['value'] for r in group]);error=float(np.max(abs(got-native)/np.maximum(abs(native),1e-25)))
    if error>3e-9:save(out/'failure.json',dict(group=[aa,z,probe,mode,pauli],got=got.tolist(),native=native.tolist(),max_relative=error));raise AssertionError('Native coordinate value mismatch')
    frames=jax.vmap(lambda state,e:a.frame(state,spec,e))(states,energies);mf=w.PROTON_MASS if probe>0 else w.NEUTRON_MASS
    points=jax.vmap(lambda frame,e,t,ph:a.point(frame,e,t,ph,mf))(frames,energies,transfers,phis);active=np.array([bool(r['angular_physical']) and r['lepton'][3]>0 for r in group])
    np.testing.assert_allclose(np.array(points.lepton)[active],np.array([r['lepton'] for r in group])[active],atol=2e-13,rtol=2e-12);np.testing.assert_allclose(np.array(points.recoil)[active],np.array([r['recoil'] for r in group])[active],atol=2e-13,rtol=2e-12)
    np.testing.assert_allclose(frames.q2_slope,[r['q2_slope'] for r in group],rtol=3e-13,atol=1e-14)
    intervals=jax.vmap(lambda frame,state,e,t:a.azimuth_interval(frame,state,spec,e,t))(frames,states,energies,transfers)
    membership=np.array(intervals.nonempty&(phis>intervals.low)&(phis<intervals.high));np.testing.assert_array_equal(membership,native>0)
    checks.append(dict(a=aa,probe=probe,mode=mode,pauli=pauli,points=len(group),max_relative=error));save(out/'progress.json',checks);print('Native beam coordinates',aa,probe,mode,'Pauli',pauli,'max relative',error,flush=True)
  save(out/'summary.json',dict(passed=True,scope=identity['scope'],points=sum(c['points'] for c in checks),max_relative_error=max(c['max_relative'] for c in checks),azimuth_membership_passed=True,xml_gradients_qualified=False,angular_total_qualified=False))
if __name__=='__main__':main()
