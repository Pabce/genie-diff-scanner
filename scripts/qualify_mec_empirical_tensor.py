#!/usr/bin/env python3
"""Two-step native XML proof of the explicit normal empirical tensor profile."""
from pathlib import Path
import argparse,json,threading
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');read=lambda p:json.loads(Path(p).read_text())
def override(consumer,key):
 if consumer=='empirical':return consumer+':'+key
 if consumer!='qe':raise ValueError('Unknown scientific consumer')
 if key=='NSV-Q3Max':return 'integrator:'+key
 if key=='EM-Q2-min':return 'cut:'+key
 if key=='CKM-Vud':return 'ckm:'+key
 if key.startswith('QvalueShift'):return 'shifter:'+key
 if key.startswith('FermiMomentumTable::'):return 'kf:'+key.rsplit('=',1)[1]
 return 'model:'+key

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();pilot=a.pilot.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
 assert read(pilot/'summary.json')['passed'];pid=read(pilot/'processing-identity.json');assert all(sha(p)==h for p,h in pid['sources'].items());sources=pid['sources']|{str(Path(__file__).resolve()):sha(Path(__file__))};references=[pilot/name for name in ['summary.json','processing-identity.json','identity.json']]
 bridge_dir=ROOT/'audit/full-port-execution-2026-10-31/mec-general/empirical-tensor-header-bridge-v1';bridge=read(bridge_dir/'result.json');assert bridge['passed'] and sha(ROOT/'out/reference/mec_empirical_tensor_profiled')==bridge['new_binary_sha256'];references +=[bridge_dir/p for p in ['source.json','result.json','identity.json']]
 for c in pid['cases']:references +=[pilot/f"{c['name']}-{suffix}.json" for suffix in ['inputs','pure-4','pure-8','comparison','native-1e-07','native-1e-09']]
 identity=dict(sources=sources,pilot_files={str(p):sha(p) for p in references},fractions=[1e-3,5e-4],gate=3e-5,native_tolerance=1e-9,native_cap_per_child=5000000);ip=out/'processing-identity.json'
 if ip.exists():assert read(ip)==identity
 atomic_json(ip,identity);stop=threading.Event()
 def pulse():
  while not stop.wait(20):print('Empirical tensor XML continuation waiting/running; pure rules and every native stencil retained',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  nid=read(bridge_dir/'identity.json');binary=ROOT/'out/reference/mec_empirical_tensor_profiled';files=[Path(p) for p in nid['files'] if Path(p)!=binary]
  with Slot():native=DirectCampaign(out,binary,files,genie=GENIE,timeout=300,native_profile=nid['native_profile'])
  reports=[]
  for c in pid['cases']:
   name=c['name'];folder=out/name;folder.mkdir(exist_ok=True);fixture=read(pilot/f'{name}-inputs.json');fine=read(pilot/f'{name}-pure-8.json');keys=fixture['keys'];p=fixture['parameters'];scales=np.maximum(abs(np.array([p[k][v] for k,v in keys])),.01);gradient=np.array(fine['gradient']);base=pid['overrides']|{override(k,v):p[k][v] for k,v in keys};checks=[]
   for col,(consumer,key) in enumerate(keys):
    for fraction in identity['fractions']:
     path=folder/f'check-{col:02}-{fraction:.0e}.json'
     if path.exists():r=read(path);assert r['passed'];checks.append(r);continue
     step=scales[col]*fraction;pair=[]
     for sign in (-1,1):
      changed=base|{override(consumer,key):p[consumer][key]+sign*step};path_native=folder/f'native-{col:02}-{fraction:.0e}-{sign}.json'
      if path_native.exists():raw=read(path_native)
      else:
       with Slot():raw=native('SuSAv2',[c['row']+[identity['native_tolerance'],identity['native_cap_per_child']]],changed);atomic_json(path_native,raw)
      h,v=raw;assert h['config']=='Default' and h['qe_config']=='SuSAv2' and h['registry_consumer']=='genie::SuSAv2QELPXSec';assert h['explicit_deterministic_child_profile'] and not h['literal_native_stochastic_Integral'] and h['integrator_algorithm']=='genie::MECXSec' and h['integrator_configuration']=='Default'
      for owner,k in keys:
       if k.startswith('FermiMomentumTable::'):continue
       registry=h['empirical_registry'] if owner=='empirical' else h['integrator_registry'] if k=='NSV-Q3Max' else h['kinematics_registry'] if k=='EM-Q2-min' else h['ckm_registry'] if k=='CKM-Vud' else h['shifter_registry'] if k.startswith('QvalueShift') else h['registry'];assert registry[k]['value']==changed[override(owner,k)]
      if ('qe','EM-Q2-min') in map(tuple,keys):assert h['optional_kinematics_added'] and h['em_q2_min']==changed['cut:EM-Q2-min']
      expected_hits=[r['hit'] for r in fixture['native_row']['children']];assert [r['hit'] for r in v['children']]==expected_hits
      for child in v['children']:
       rr=child['projection'];assert rr['q3max']==changed['integrator:NSV-Q3Max'] and rr['kf_reference']==changed['kf:1000060120'] and rr['kf_target']==changed['kf:1000200400'];assert rr['status']==0 and rr['calls']==rr['evaluations'] and 0<rr['calls']<rr['cap']==5000000 and np.isfinite(rr['value']) and np.isfinite(rr['error_estimate']) and 0<=rr['error_estimate']<=identity['native_tolerance']*abs(rr['value'])
      assert np.isfinite(v['value']);pair.append(v['value'])
     fd=(pair[1]-pair[0])/(2*step);error=abs(fd-gradient[col])*scales[col]/abs(fine['value']);r=dict(passed=bool(error<identity['gate']),consumer=consumer,key=key,fraction=fraction,step=float(step),native=float(fd),pure=float(gradient[col]),scaled_error=float(error));atomic_json(path,r);assert r['passed'],r;checks.append(r);print('Empirical tensor native FD passed',name,consumer,key,fraction,error,flush=True)
   r=dict(passed=True,name=name,coordinates=len(keys),checks=len(checks),max_scaled_fd=max(x['scaled_error'] for x in checks));atomic_json(folder/'summary.json',r);reports.append(r)
  assert all(sha(p)==h for p,h in sources.items()) and all(sha(p)==h for p,h in identity['pilot_files'].items());atomic_json(out/'summary.json',dict(passed=True,profiles=reports,sources=sources,pilot_files=identity['pilot_files'],native_new=native.calls,native_reused=native.cached,scope='Two recorded Ar40 E.3 CC/EM pn normal empirical rates with live deterministic SuSA children; selected parent/QE XML controls at two fresh native steps. No literal stochastic/cached Integral or full tune promotion.'))
 finally:stop.set()
if __name__=='__main__':main()
