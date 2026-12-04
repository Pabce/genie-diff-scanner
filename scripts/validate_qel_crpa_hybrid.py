#!/usr/bin/env python3
"""Bounded named microscopic/hybrid QE value pilot, original explicit assets."""
from pathlib import Path
import argparse,json,math,threading,time
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/qel-crpa-hybrid';ASSETS=GENIE/'data/evgen/hadron_tensors/crpa_susav2'
CONFIGS=('CRPA','HF','CRPASuSAv2Hybrid','HFSuSAv2Hybrid','CRPAPW','HFPW','CRPAPWSuSAv2Hybrid','HFPWSuSAv2Hybrid','SuSAv2Blend')

def rows():
 result=[]
 for target in (1000060120,1000080160,1000180400,1000200400):
  for probe in (14,-14):
   for q0,q3 in ((.0331,.2837),(.0832,.4136),(.2133,.6738)):
    energy=1.;mass=.1056583745;tl=energy-q0-mass;kf=math.sqrt(tl*tl+2*mass*tl);cos=(energy*energy+kf*kf-q3*q3)/(2*energy*kf);result.append([target,probe,2112 if probe>0 else 2212,energy,tl,cos])
 return result

def campaign(out):
 plan=json.loads((ROOT/'audit/full-port-execution-2026-10-31/qel-susav2-general/source-v1/plan.json').read_text());assets=[Path(r['path']) for r in plan['assets'] if any(s in r['key'] for s in ('QE_CRPA','QE_HF','QE_SuSABlend'))];assert len(assets)==76 and all(p.exists() for p in assets)
 files=assets+[ROOT/'reference/qel_crpa_hybrid.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/qel-crpa-hybrid-build-command.json']
 files += [GENIE/'src'/p for p in ('Physics/QuasiElastic/XSection/SuSAv2QELPXSec.cxx','Physics/QuasiElastic/XSection/SuSAv2QELPXSec.h','Physics/HadronTensors/SuSAv2QELHadronTensorModel.cxx','Physics/HadronTensors/TabulatedHadronTensorModelI.cxx','Physics/HadronTensors/TabulatedLabFrameHadronTensor.cxx','Physics/HadronTensors/TabulatedLabFrameHadronTensor.h','Framework/Numerical/BLI2DNonUnifObjectGrid.h','Physics/Multinucleon/XSection/MECUtils.cxx','Physics/NuclearState/FermiMomentumTable.cxx','Physics/NuclearState/FermiMomentumTablePool.cxx','Physics/Common/QvalueShifter.cxx','Framework/Conventions/Constants.h')]
 return DirectCampaign(out,ROOT/'out/reference/qel_crpa_hybrid',files,genie=GENIE,timeout=180,native_profile='named_CRPA_HF_PW_SuSABlend_fresh_direct_weak_CC;original_assets;no_native_Integral')

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--models',nargs='+',default=list(CONFIGS),choices=CONFIGS);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/qel_crpa_hybrid.py']+[ROOT/'src/genie_diff_scanner'/p for p in ('models/qel_susav2_general.py','models/tensor_weak.py','models/nuclear_general.py','models/mec_controls.py','assets/tensors.py','core/contracts.py')]
 sources={str(p.resolve()):sha(p) for p in paths};identity=dict(sources=sources,models=args.models,rows=rows(),gate=3e-10,asset_policy='strict_original')
 ip=out/'processing-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('CRPA/HF/hybrid native point pilot waiting/running; each native vector and pure case checkpointed',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with Slot():
   native=campaign(out)
   import jax
   jax.config.update('jax_enable_x64',True)
   from genie_diff_scanner.models import qel_crpa_hybrid as m
   from genie_diff_scanner.models.nuclear_general import Target,load_fermi_table
  reports=[]
  for config in args.models:
   for label,overrides in [('named',{}),('optional',{'model:QvalueShifterAlg':'genie::QvalueShifter/Default','shifter:QvalueShiftDefault':.07,'shifter:QvalueShift@Pdg=1000180400':-.03})]:
    final=out/f'{config}-{label}.json'
    if final.exists():r=json.loads(final.read_text());assert r['passed'];reports.append(r);continue
    path=out/f'{config}-{label}-native.json'
    if path.exists():raw=json.loads(path.read_text())
    else:
     with Slot():raw=native(config,identity['rows'],overrides);atomic_json(path,raw)
    h=raw[0];assert h['registry']['Model-Config']['value']==m.CONFIGS[config];table=load_fermi_table(h['resolved_xml']['FermiMomentumTables.xml'],h['kf_table']);assets={};cases=[]
    with Slot():
     for index,(row,rr) in enumerate(zip(identity['rows'],raw[1:])):
      path=out/f'{config}-{label}-pure-{index:02}.json'
      if path.exists():case=json.loads(path.read_text());assert case['passed'];cases.append(case);continue
      target,probe,hit,energy,tl,cos=row;t=Target((target//10)%1000,(target//10000)%1000);profile,kf=m.profile_from_table(t,probe,hit,config,table,table_name=h['kf_table'],blend_mode=h['registry']['Blend-Mode']['value'],qvalue_shifter=label=='optional',reference_q_value=rr['reference_q_value']);assert profile.reference.pdg==rr['reference_tensor_pdg'];parameters={k:v['value'] for k,v in h['registry'].items() if v['type']=='double'}|kf|{'CKM-Vud':h['ckm_registry']['CKM-Vud']['value']}
      if label=='optional':parameters|={k:v['value'] for k,v in h['shifter_registry'].items() if v['type']=='double'}
      parameters={k:float(parameters[k]) for k in m.parameter_keys(profile,parameters)};selected=[];asset_records={}
      for key in m.tensor_keys(profile):
       assetpath=ASSETS/h['tensor_registry'][key]['value']
       if key not in assets:assets[key]=m.load_tensor(assetpath,profile,key,expected_sha256=sha(assetpath))
       asset=assets[key];selected.append(asset.tensor);asset_records[key]=dict(path=asset.path,sha256=asset.sha256,kind=asset.kind)
      if profile.needs_microscopic:bank=m.Tensors(*selected) if profile.needs_blend else m.Tensors(*selected,None)
      else:bank=m.Tensors(None,None,None,selected[0])
      value=jax.jit(lambda p:m.differential(bank,profile,p,energy,tl,cos,incident_mass=rr['incident_mass'],final_mass=rr['final_mass'],alpha=h['alpha'],fermi_constant=h['gf']))(parameters);number=float(value.total);err=abs(number-rr['value'])/max(abs(rr['value']),1e-30);case=dict(passed=bool(int(value.value_status[0])<=1 and err<identity['gate']),row=row,parameters=parameters,pure=number,native=rr['value'],relative=err,value_status=int(value.value_status[0]),gradient_status=int(value.gradient_status[0]),assets=asset_records);atomic_json(path,case);jax.clear_caches();assert case['passed'],case
      cases.append(case)
    record=dict(passed=True,model=config,label=label,cases=cases,max_relative=max(c['relative'] for c in cases),positive=sum(c['pure']>0 for c in cases));atomic_json(final,record);reports.append(record);print('CRPA/HF/hybrid value profile completed',config,label,len(cases),record['max_relative'],flush=True)
  assert all(sha(p)==h for p,h in sources.items());atomic_json(out/'summary.json',dict(passed=True,sources=sources,scope='Named microscopic/PW/blend weak signed muon CC24-point profiles C12/O16/Ar40/Ca40,three unshifted q0 selectors,nominal/optional target shifts; values only,no gradients/integrals/tune promotion.',profiles=len(reports),values=sum(len(r['cases']) for r in reports),max_relative=max(r['max_relative'] for r in reports),native_new=native.calls,native_reused=native.cached))
 finally:stop.set()
if __name__=='__main__':main()
