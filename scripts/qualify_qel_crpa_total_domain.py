#!/usr/bin/env python3
"""Native two-step XML FD for separately refined microscopic QE total-domain projections."""
from pathlib import Path
import argparse,json,threading,time
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from qualify_qel_susav2_xml_integrals import override_key as point_override
def override_key(key):return "integrator:"+key if key=="NSV-Q3Max" else point_override(key)
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');read=lambda p:json.loads(Path(p).read_text())
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();pilot=args.pilot.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);summary=read(pilot/'summary.json');assert summary['passed'];pid=read(pilot/'processing-identity.json');assert all(sha(p)==h for p,h in pid['sources'].items())
 sources=dict(pid['sources'])|{str(Path(__file__).resolve()):sha(Path(__file__).resolve()),str(ROOT/'scripts/qualify_qel_susav2_xml_integrals.py'):sha(ROOT/'scripts/qualify_qel_susav2_xml_integrals.py')};refs=[pilot/'summary.json',pilot/'processing-identity.json',pilot/'identity.json']
 for case in pid['cases']:refs +=[pilot/f"{case['name']}-{suffix}.json" for suffix in ['inputs','pure-4','pure-8','comparison','native-1e-07','native-1e-09']]
 identity=dict(sources=sources,pilot_files={str(p):sha(p) for p in refs},fractions=[1e-3,5e-4],gate=3e-5,native_tolerance=1e-9,native_cap=5000000)
 ip=out/'processing-identity.json'
 if ip.exists():assert read(ip)==identity
 atomic_json(ip,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('Microscopic total-domain XML qualification waiting/running; saved pure rules and native vectors retained',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  nid=read(pilot/'identity.json');binary=ROOT/'out/reference/qel_crpa_total_domain_checked';files=[Path(p) for p in nid['files'] if Path(p)!=binary]
  with Slot():native=DirectCampaign(out,binary,files,genie=GENIE,timeout=300,native_profile=nid['native_profile'])
  reports=[]
  for case in pid['cases']:
   name=case['name'];folder=out/name;folder.mkdir(exist_ok=True);fixture=read(pilot/f'{name}-inputs.json');fine=read(pilot/f'{name}-pure-8.json');parameters=fixture['parameters'];keys=fixture['keys'];scales=np.maximum(abs(np.array([parameters[k] for k in keys])),.01);gradient=np.array(fine['gradient']);value=fine['value'];base=pid['overrides']|{override_key(k):v for k,v in parameters.items()};checks=[]
   for col,key in enumerate(keys):
    for fraction in identity['fractions']:
     path=folder/f'check-{col:02}-{fraction:.0e}.json'
     if path.exists():r=read(path);assert r['passed'];checks.append(r);continue
     step=scales[col]*fraction;pair=[]
     for sign in (-1,1):
      overrides=base|{override_key(key):parameters[key]+sign*step};p=folder/f'native-{col:02}-{fraction:.0e}-{sign}.json'
      if p.exists():raw=read(p)
      else:
       with Slot():raw=native(case['config'],[case['row']+[identity['native_tolerance'],identity['native_cap']]],overrides);atomic_json(p,raw)
      h,v=raw
      for k in keys:
       if k.startswith('FermiMomentumTable::'):continue
       reg=h['integrator_registry'] if k=='NSV-Q3Max' else h['kinematics_registry'] if k=='EM-Q2-min' else h['ckm_registry'] if k=='CKM-Vud' else h['shifter_registry'] if k.startswith('QvalueShift') else h['registry'];assert reg[k]['value']==overrides[override_key(k)]
      assert v['q3max']==overrides['integrator:NSV-Q3Max'] and h['integrator_algorithm']=='genie::MECXSec' and h['integrator_configuration']=='Default'
      assert v['reference_tensor_pdg']==fixture['meta']['reference_tensor_pdg']
      if 'EM-Q2-min' in keys:assert h['optional_kinematics_added'] and h['em_q2_min']==overrides['cut:EM-Q2-min']
      for field,ion in [('kf_target',1000200400),('kf_reference',1000080160 if 'Ca40' in name else 1000200400)]:
       k=f'FermiMomentumTable::SuSA::p@Pdg={ion}'
       if k in keys:assert v[field]==overrides[override_key(k)]
      assert v['status']==0 and v['calls']==v['evaluations'] and v['calls']<v['cap'] and np.isfinite(v['value']) and np.isfinite(v['error_estimate']) and 0<=v['error_estimate']<=identity['native_tolerance']*abs(v['value']);pair.append(v['value'])
     fd=(pair[1]-pair[0])/(2*step);error=abs(fd-gradient[col])*scales[col]/abs(value);r=dict(passed=bool(error<identity['gate']),key=key,fraction=fraction,step=float(step),native=float(fd),pure=float(gradient[col]),scaled_error=float(error));atomic_json(path,r);assert r['passed'],r;checks.append(r);print('Microscopic total-domain XML FD passed',name,key,fraction,error,flush=True)
   report=dict(passed=True,name=name,coordinates=len(keys),checks=len(checks),max_scaled_fd=max(c['scaled_error'] for c in checks));atomic_json(folder/'summary.json',report);reports.append(report)
  assert all(sha(p)==h for p,h in sources.items()) and all(sha(p)==h for p,h in identity['pilot_files'].items());atomic_json(out/'summary.json',dict(passed=True,profiles=reports,sources=sources,pilot_files=identity['pilot_files'],native_new=native.calls,native_reused=native.cached,scope='Two recorded E.3 signed-muon weak CRPA Ca40 NSV-Q3Max.2 and HF-hybrid Ar40 NSV-Q3Max.1 projections over native MECXSec rectangle with optional shifts; all selected XML coordinates at two fresh native steps, prior exact pure4/8 rules reused. Earlier broader HF cap failure retained; no broader geometry/tune/stochastic native MEC Integral promotion.'))
 finally:stop.set()
if __name__=='__main__':main()
