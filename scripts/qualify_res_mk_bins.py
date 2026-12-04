#!/usr/bin/env python3
"""Native two-step XML checks of an already-refined MK outgoing-bin rule."""
import argparse,json
from pathlib import Path
import numpy as np
from direct_native_campaign import DirectCampaign,sha,digest
from genie_diff_scanner.inventory.native import atomic_json
from validate_res_mk import ROOT,GENIE,source_closure,inputs
from res_mk_validation_lock import heavy


def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--pilot',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
 args=ap.parse_args()
 pilot=args.pilot.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 summary=json.loads((pilot/'summary.json').read_text())
 source=summary['source_hashes']
 assert all(sha(ROOT/f)==value for f,value in source.items()),'Pilot source drift'
 assert summary['state']=='refinement_passed'
 rule=summary['records'];cases=summary['cases'];keys=summary['xml_keys'];orders=summary['orders']
 assert len(rule)==len(cases) and all('jacobian' in r and r['topology_regular'] for r in rule)
 refinement=summary['refinement']
 assert len(refinement)==len(cases)
 assert all(r['relative_value']<2e-6 and r['scaled_gradient']<2e-5 for r in refinement),refinement
 build=json.loads((ROOT/'out/reference/res-mk-bins-build-receipt.json').read_text())
 assert sha(ROOT/'reference/res_mk_bins.cxx')==build['source_sha256'] and sha(ROOT/'out/reference/res_mk_bins')==build['binary_sha256']
 native=DirectCampaign(out,ROOT/'out/reference/res_mk_bins',source_closure()+[ROOT/'reference/res_mk_bins.cxx',ROOT/'out/reference/res-mk-bins-build-command.json',GENIE/'src/Physics/Resonance/EventGen/SPPEventGenerator.cxx'],genie=GENIE,timeout=240,
  native_profile='supported_MK_density_rectangular_outgoing_lepton_bin_mean_mass_both_massive_branches')
 assert len(orders)==len(cases) and all(r['orders'][1]==orders[i] for i,r in enumerate(refinement))
 rows=[[x['channel'],x['probe'],x['energy'],*x['bin'],order] for x,order in zip(cases,orders)]
 with heavy('MK bin XML nominal'):base=native('NoPauliBlock',rows,{'MK-WMax':1.55})
 p,_,_=inputs(base[0]);nominal={**p['CC'],**p['NC']};assert set(keys)==set(nominal)
 values=np.array([r['value'] for r in rule]);jac=np.array([r['jacobian'] for r in rule]);scale=np.maximum(abs(values),1e-25)
 np.testing.assert_allclose(values,[r['value'] for r in base[1:]],rtol=2e-7,atol=1e-27)
 identity=dict(source=source,validator_sha256=sha(Path(__file__)),native_identity=native.identity_hash,
  pilot_summary_sha256=sha(pilot/'summary.json'),pilot_processing_sha256=sha(pilot/'processing-identity.json'),cases=cases,orders=orders,keys=keys,
  refinement=refinement,parameters=nominal,scaled_derivative_gate=2e-4)
 ip=out/'processing-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity);checks=[]
 for column,key in enumerate(keys):
  with heavy('MK bin XML coordinate '+key):
   assert all(sha(ROOT/f)==value for f,value in source.items()),'Pilot source drift'
   for fraction in (5e-5,1.25e-5):
    step=fraction*max(abs(nominal[key]),1e-4);pair=[]
    for sign in (-1,1):
     result=native('NoPauliBlock',rows,{'MK-WMax':1.55,key:nominal[key]+sign*step})
     changed,_,_=inputs(result[0]);expected=dict(nominal);expected[key]+=sign*step
     assert {**changed['CC'],**changed['NC']}==expected,'Native XML resolution mismatch'
     assert all(r['finite'] for r in result[1:]);pair.append(np.array([r['value'] for r in result[1:]]))
    fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,column])*max(abs(nominal[key]),1e-4)/scale))
    record=dict(key=key,step=step,scaled_error=error,ad=jac[:,column].tolist(),native_fd=fd.tolist())
    checks.append(record);atomic_json(out/'progress.json',dict(identity=digest(identity),checks=checks))
    assert np.isfinite(error) and error<identity['scaled_derivative_gate'],record
   print(f'MK bin XML {column+1}/{len(keys)} {key}: passed',flush=True)
 atomic_json(out/'summary.json',dict(state='passed',identity=digest(identity),checks=checks,keys=keys,cases=cases,
  max_scaled_error=max(r['scaled_error'] for r in checks),orders=orders,refinement=refinement,
  scope='Three explicit free NoPauliBlock outgoing Eprime/cosine bins; supported density and two-branch massive geometry; no native cached/GSL total claim',units='GeV^-2 per free hit nucleon'))


if __name__=='__main__':main()
