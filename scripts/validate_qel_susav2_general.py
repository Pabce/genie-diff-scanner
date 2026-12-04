#!/usr/bin/env python3
"""Bounded fresh-process general-target named SuSAv2 QE point pilot."""
from pathlib import Path
import argparse,json,math,threading,time
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
BASE=ROOT/'audit/full-port-execution-2026-10-31/qel-susav2-general'
ASSETS=GENIE/'data/evgen/hadron_tensors/crpa_susav2'

def campaign(out):
 files=[ROOT/'reference/qel_susav2_general.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/qel-susav2-general-build-command.json']
 files += [GENIE/'src'/p for p in ('Physics/QuasiElastic/XSection/SuSAv2QELPXSec.cxx','Physics/QuasiElastic/XSection/SuSAv2QELPXSec.h','Physics/HadronTensors/SuSAv2QELHadronTensorModel.cxx','Physics/HadronTensors/TabulatedHadronTensorModelI.cxx','Physics/HadronTensors/TabulatedLabFrameHadronTensor.cxx','Physics/HadronTensors/TabulatedLabFrameHadronTensor.h','Framework/Numerical/BLI2DNonUnifObjectGrid.h','Physics/Multinucleon/XSection/MECUtils.cxx','Physics/NuclearState/FermiMomentumTable.cxx','Physics/NuclearState/FermiMomentumTablePool.cxx','Physics/Common/QvalueShifter.cxx','Framework/Conventions/Constants.h')]
 files += [ASSETS/n for n in ('SuSAv2_1000060120_QE_Full.dat','SuSAv2_1000060120_QE_EM_proton.dat','SuSAv2_1000060120_QE_EM_neutron.dat')]
 assert all(p.exists() for p in files),[p for p in files if not p.exists()]
 return DirectCampaign(out,ROOT/'out/reference/qel_susav2_general',files,genie=GENIE,timeout=180,native_profile='named_SuSAv2_fresh_direct_QEL_Tlctl;positive_electron_and_CC;original_assets_with_audited_EM_zero_tail;no_native_Integral')

def point_rows():
 result=[];masses={11:.0005109989461,12:.0005109989461,14:.1056583745,16:1.77686}
 for target in (1000060120,1000180400):
  for probe,hit in ((11,2212),(11,2112),(12,2112),(-12,2212),(14,2112),(-14,2212),(16,2112),(-16,2212)):
   energy=5. if abs(probe)==16 else 1.;mf=masses[abs(probe)]
   for q0,q3 in ((.173,.521),(.327,.913),(.079,.387)):
    kinetic=energy-q0-mf;kf=math.sqrt(kinetic*kinetic+2*mf*kinetic);cosine=(energy*energy+kf*kf-q3*q3)/(2*energy*kf)
    if -1<cosine<1:result.append([target,probe,hit,energy,kinetic,cosine])
 return result

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
 sources={str(p):sha(p) for p in [Path(__file__),ROOT/'src/genie_diff_scanner/models/qel_susav2_general.py',ROOT/'src/genie_diff_scanner/models/tensor_weak.py',ROOT/'src/genie_diff_scanner/models/mec_controls.py',ROOT/'src/genie_diff_scanner/models/nuclear_general.py',ROOT/'src/genie_diff_scanner/assets/tensors.py',ROOT/'src/genie_diff_scanner/core/contracts.py']}
 ip=out/'processing-identity.json';identity=dict(sources=sources,gate=3e-10,asset_policy='g21_verified_zero_tail',rows=point_rows())
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('SuSAv2 QE point pilot waiting/running; complete native vectors and pure cases checkpointed',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with Slot():
   native=campaign(out)
   import jax
   jax.config.update('jax_enable_x64',True)
   import jax.numpy as jnp
   from genie_diff_scanner.models import qel_susav2_general as m
   from genie_diff_scanner.models.nuclear_general import Target,load_fermi_table
  reports=[]
  for label,overrides in [('named',{}),('optional',{'model:QvalueShifterAlg':'genie::QvalueShifter/Default','shifter:QvalueShiftDefault':.07,'shifter:QvalueShift@Pdg=1000180400':-.03})]:
   path=out/(label+'.json')
   if path.exists():record=json.loads(path.read_text());assert record['passed'];reports.append(record);continue
   with Slot():
    raw=native('SuSAv2',identity['rows'],overrides);atomic_json(out/(label+'-native.json'),raw)
   with Slot():
    header=raw[0];table=load_fermi_table(header['resolved_xml']['FermiMomentumTables.xml'],header['kf_table']);records=[];assets={};model_parameters={k:v['value'] for k,v in header['registry'].items() if v['type']=='double'}
    for row,rr in zip(identity['rows'],raw[1:]):
     target,probe,hit,energy,kinetic,cosine=row;t=Target((target//10)%1000,(target//10000)%1000)
     profile,kf=m.profile_from_table(t,probe,hit,table,table_name=header['kf_table'],qvalue_shifter=label=='optional',reference_q_value=rr['reference_q_value'])
     p=model_parameters|kf|{'EM-Q2-min':header['em_q2_min'],'CKM-Vud':header['ckm_registry']['CKM-Vud']['value']}
     if label=='optional':p|={k:v['value'] for k,v in header['shifter_registry'].items() if v['type']=='double'}
     p={k:float(p[k]) for k in m.parameter_keys(profile,p)}
     assetpath=ASSETS/header['tensor_registry'][profile.kind+'@Pdg=1000060120']['value']
     if profile.kind not in assets:assets[profile.kind]=m.load_tensor(assetpath,profile,expected_sha256=sha(assetpath),policy=identity['asset_policy'])
     asset=assets[profile.kind]
     result=jax.jit(lambda pp,e,t,c:m.differential(asset.tensor,profile,pp,e,t,c,incident_mass=rr['incident_mass'],final_mass=rr['final_mass'],alpha=header['alpha'],fermi_constant=header['gf']))(p,energy,kinetic,cosine)
     value=float(result.total);error=abs(value-rr['value'])/max(abs(rr['value']),1e-30)
     record=dict(row=row,parameters=p,pure=value,native=rr['value'],error=error,value_status=int(result.value_status[0]),gradient_status=int(result.gradient_status[0]),asset_sha256=asset.sha256,compatibility_zero_rows=asset.compatibility_zero_rows)
     records.append(record);assert int(result.value_status[0])<=1 and error<identity['gate'],record
    record=dict(passed=True,label=label,cases=records,max_relative=max(r['error'] for r in records),positive=sum(r['pure']>0 for r in records));atomic_json(path,record);reports.append(record);print('SuSAv2 QE checkpoint',label,len(records),record['max_relative'],flush=True);jax.clear_caches()
  assert sources=={p:sha(p) for p in sources}
  atomic_json(out/'summary.json',dict(passed=True,scope='Named SuSAv2 C12/Ar40 direct QE electron species and six signed neutrino flavors; nominal/optional QvalueShifter point values only',sources=sources,profiles=len(reports),values=sum(len(r['cases']) for r in reports),max_relative=max(r['max_relative'] for r in reports),native_new=native.calls,native_cached=native.cached))
 finally:stop.set()
if __name__=='__main__':main()
