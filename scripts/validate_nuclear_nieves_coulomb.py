#!/usr/bin/env python3
"""Fixed-state native Coulomb profile and independently refined potential composition."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_coulomb as model,nuclear_coulomb as vc,nuclear_qel_com as com,nuclear_general as nuclear,free_weak as w
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves';GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');a=ap.parse_args();out=a.output.resolve()
 build_path=ROOT/'out/reference/nuclear-nieves-coulomb-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_nieves_coulomb';assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
 external=dict(read(BASE/'medium-pilot-v2/identity.json')['external'])
 for name in ('src/Physics/Common/QvalueShifter.cxx','src/Physics/Common/QvalueShifter.h','src/Physics/QuasiElastic/XSection/NievesQELCCPXSec.h'):
  path=GENIE/name;external[str(path)]=sha(path)
 assert all(sha(p)==h for p,h in external.items());verify_xml_namespace(GENIE/'config',external)
 paths=[Path(__file__),build_path]+[ROOT/'src/genie_diff_scanner/models'/f'{name}.py' for name in ('nuclear_nieves_coulomb','nuclear_coulomb','nuclear_nieves_rpa','nuclear_nieves','nuclear_nieves_tensor','nuclear_qel_com','nuclear_general','free_weak','free_weak_com','elastic_form_factors','mec_controls')]+[ROOT/'src/genie_diff_scanner/numerics/moving_boundary.py',ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'scripts/validate_nuclear_smith_moniz.py']
 profiles=[dict(rpa=rpa,mode=mode,r0=1.4,scale=1.,default_shift=.03,c12_shift=.08) for rpa in (False,True) for mode in ('VertexGenerator','Nieves')]+[dict(rpa=True,mode='VertexGenerator',r0=1.4,scale=scale,default_shift=0.,c12_shift=0.) for scale in (0.,-1.)]
 rows=[(probe,a,z,e,.13,-.08,.2,.025,1.3,c,.9,mode) for probe in (12,-12,14,-14,16,-16) for a,z in ((12,6),(40,18),(208,82)) for e in (.8,8.) for c in (-.4,.6) for mode in ('UseNuclearModel','OnShell')]
 identity=dict(files={str(p):sha(p) for p in paths},external=external,build=build,profiles=profiles,rows=rows,rules=[128,256],gates=dict(density=3e-11,potential=2e-11,refinement=2e-10,public_bridge=3e-12),scope='Explicit native-default-potential fixed-state density and separately converged linked-integrand-potential composition; signed responses retained, all raw gradients unqualified; no averages/totals')
 identity=json.loads(json.dumps(identity))
 if out.exists():assert a.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 content=''.join(' '.join(map(str,r))+'\n' for r in rows);request=out/'request.txt'
 if request.exists():assert request.read_text()==content
 else:request.write_text(content)
 allchecks=[]
 for i,profile in enumerate(profiles):
  folder=out/f'profile-{i}';folder.mkdir(exist_ok=True);done=folder/'summary.json'
  if done.exists():result=read(done);assert all(sha(p)==h for p,h in result['files'].items());allchecks.extend(result['checks']);continue
  output=folder/'native.jsonl';receipt=folder/'receipt.json';command=[str(binary),str(request),str(output),'1',str(int(profile['rpa'])),profile['mode'],str(profile['r0']),str(profile['scale']),str(profile['default_shift']),f"QvalueShift@Pdg=1000060120={profile['c12_shift']}"]
  with slot(f'Nieves Coulomb native profile {i+1}/{len(profiles)}'):
   assert all(sha(p)==h for p,h in identity['files'].items())
   if receipt.exists():r=read(receipt);assert r['command']==command and sha(request)==r['request_sha256'] and sha(output)==r['output_sha256'];assert all(sha(p)==h for p,h in r['images'].items())
   else:
    assert not output.exists();start=time.monotonic()
    with (folder/'native.log').open('w') as log:r=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=240)
    r.check_returncode();meta=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}))
  time.sleep(2)
  with slot(f'Nieves Coulomb pure profile {i+1}/{len(profiles)}'):
   meta,*data=[json.loads(line) for line in output.read_text().splitlines()];assert len(data)==len(rows)
   reg=meta['registry'];assert reg['Coulomb']['value'] is True and reg['RPA']['value']==profile['rpa'] and reg['DoPauliBlocking']['value'] is True
   assert meta['resolved_r0']==profile['r0'] and meta['resolved_scale']==profile['scale'] and meta['resolved_rmax_mode']==profile['mode']
   assert meta['lindhard_lfg_empty_target'] and meta['nuclear_registry']['NuclearModel']['value']==dict(name='genie::LocalFGM',config='Default')
   assert reg['QvalueShifterAlg']['value']==dict(name='genie::QvalueShifter',config='Default')
   shifter=meta['shifter_registry'];assert shifter['QvalueShiftDefault']['value']==profile['default_shift'] and shifter['QvalueShift@Pdg=1000060120']['value']==profile['c12_shift']
   assert reg['FormFactorsAlg']['value']==dict(name='genie::LwlynSmithFFCC',config='Dipole')
   assert meta['ff_registry']['ElasticFormFactorsModel']['value']==dict(name='genie::BBA07ELFormFactorsModel',config='Default') and meta['ff_registry']['AxialFormFactorModel']['value']==dict(name='genie::DipoleAxialFormFactorModel',config='Default')
   parameters={k:float(v['value']) for section in ('elastic_registry','axial_registry','registry') for k,v in meta[section].items() if k in w.cc_parameter_keys()};assert set(parameters)==set(w.cc_parameter_keys());keys=tuple(parameters);pv=jnp.array([parameters[k] for k in keys])
   cp=vc.Parameters(profile['r0'],profile['scale'],meta['alpha'],meta['pauli_hbarc']);rules=[gauss_legendre(order) for order in identity['rules']];evaluators={};potentials={};checks=[]
   for j,(row,requested) in enumerate(zip(data,rows)):
    assert [row['probe'],row['a'],row['z'],row['energy'],*row['momentum'],row['removal_input'],row['radius'],row['cosine'],row['phi'],row['binding_mode']]==list(requested)
    shift=profile['c12_shift'] if row['a']==12 and row['z']==6 else profile['default_shift'];assert row['selected_shift']==shift and row['assume_free']==(row['binding_mode']=='OnShell')
    spec=com.Spec(nuclear.Target(row['a'],row['z'],row['probe']>0),row['probe'],row['binding_mode'],True)
    for species,field in ((row['probe']>0,'lindhard_kf_initial'),(row['probe']<0,'lindhard_kf_final')):
     expected_kf=float(nuclear.local_fermi_momentum(row['radius'],nuclear.Target(row['a'],row['z'],species),hbarc=meta['pauli_hbarc']));assert abs(expected_kf-row[field])<2e-15
    targetkey=(row['a'],row['z'],row['radius'])
    if targetkey not in potentials:potentials[targetkey]=[float(vc.potential(cp,spec.target,row['radius'],rule,mode=profile['mode']).values[0]) for rule in rules]
    cpots=potentials[targetkey];nativepots=[r['potential'] for r in row['potential_projection']];expected=[row['value']]+[r['density'] for r in row['potential_projection']]
    assert all(r['status']==0 for r in row['potential_projection'])
    perr=max(abs(p-v)/max(abs(v),1e-28) for p,v in zip(cpots,nativepots));assert perr<identity['gates']['potential']
    assert abs(nativepots[0]-nativepots[1])/max(abs(nativepots[1]),1e-28)<identity['gates']['refinement']
    bridge=abs(row['public_bridge']-row['value'])/max(abs(row['value']),1e-28);assert bridge<identity['gates']['public_bridge'],(j,bridge,row)
    key=(row['probe'],row['a'],row['z'],row['binding_mode'])
    if key not in evaluators:
     evaluators[key]=jax.jit(lambda p,state,coords,pot,shift,spec=spec:model.differential_at_potential(dict(zip(keys,p)),state,spec,*coords[:3],radius=coords[3],potential=pot,relative_q_shift=shift,do_rpa=profile['rpa'],hbarc=meta['pauli_hbarc'],gf=meta['gf'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min']))
    state=com.State(*(jnp.asarray(row[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')));coords=jnp.array([row[k] for k in ('energy','cosine','phi','radius')]);actual=[]
    for pot,reference in zip([row['native_vcr']]+cpots,expected):
     result=evaluators[key](pv,state,coords,jnp.asarray(pot),jnp.asarray(shift));value=float(result.values[0]);status=int(result.value_status[0]);expected_status=Status.UNQUALIFIED if reference<0 else Status.PHYSICAL_ZERO if reference==0 else Status.OK
     assert status==expected_status and np.isfinite(value),(j,status,reference);actual.append(value)
    errors=[abs(x-y)/max(abs(y),1e-28) for x,y in zip(actual,expected)];refine=abs(actual[1]-actual[2])/max(abs(actual[2]),1e-28)
    record=dict(index=j,expected=expected,actual=actual,relative=errors,potential_relative=perr,public_bridge_relative=bridge,rule_refinement=refine,native_default_vs_refined=abs(expected[0]-expected[2])/max(abs(expected[2]),1e-28))
    checks.append(record)
    if max(errors)>=identity['gates']['density'] or refine>=identity['gates']['refinement']:
     save(folder/'failure.json',dict(record=record,native=row));raise AssertionError(record)
   result=dict(passed=True,profile=profile,checks=checks,maximum_relative=max(max(r['relative']) for r in checks),maximum_potential_relative=max(r['potential_relative'] for r in checks),maximum_default_vs_refined=max(r['native_default_vs_refined'] for r in checks),files={str(p):sha(p) for p in (request,output,receipt)})
   save(done,result);allchecks.extend(checks);print({'profile':i,'points':len(checks),'maximum_relative':result['maximum_relative']},flush=True)
  time.sleep(2)
 save(out/'summary.json',dict(passed=True,scope=identity['scope'],profiles=len(profiles),points=len(allchecks),maximum_relative=max(max(r['relative']) for r in allchecks),maximum_default_vs_refined=max(r['native_default_vs_refined'] for r in allchecks),gradients_or_integrals_qualified=False))
if __name__=='__main__':main()
