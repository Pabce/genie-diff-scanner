#!/usr/bin/env python3
"""Bounded fresh-state versus reused-state native Rein DFR diagnostic."""
import argparse,json
from pathlib import Path
from direct_native_campaign import DirectCampaign,sha
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 sources=[ROOT/'reference/diffractive_history.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/diffractive-history-build-command.json']
 sources += [GENIE/'src'/p for p in ('Physics/Diffractive/XSection/ReinDFRPXSec.cxx','Physics/Diffractive/XSection/DFRXSec.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Utils/KineUtils.cxx','Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Interaction/Interaction.cxx','Framework/Interaction/Kinematics.cxx','Framework/Interaction/Target.cxx','Framework/Conventions/Constants.h','Framework/Conventions/Controls.h','Framework/Utils/HadXSUtils.cxx','Framework/Utils/HadXSUtils.h')]
 with Slot():
  native=DirectCampaign(out,ROOT/'out/reference/diffractive_history',sources,genie=GENIE,native_profile='explicit_direct_ReinDFR_reused_vs_fresh_state_history_diagnostic_no_skip_bits')
  rows=[[3.,.2,.3,.2,.01,.95,.2],[3.,.05,.5,.1,.01,.95,.2],[1.,.05,.5,.1,.01,.95,.2],[5.,.1,.4,.2,.01,.99,.2]]
  raw=native('ReinDFRHistory',rows);checks=[]
  for row,result in zip(rows,raw[1:]):
   assert result['valid_process'] and result['target_A']==result['target_Z']==1,result
   checks.append(dict(input=row,native=result,history_dependence=result['fresh']!=result['after_previous'],restored_on_repeat=result['fresh']==result['repeated']))
  found=any(r['history_dependence'] and r['restored_on_repeat'] and r['native']['fresh']>0 for r in checks)
  atomic_json(out/'summary.json',dict(history_dependence_confirmed=found,rows=checks,sources={str(p):sha(p) for p in [Path(__file__),*sources]},disposition=('Confirmed native state-history defect: native DFR total reuse cannot be treated as stateless physics; fresh-state direct point profile remains separate.' if found else 'No history difference established by these cases; no source-defect or total-closure conclusion.'),source_cause='KPhaseSpace::IsAllowed obtains Q2Lim_W using any previously stored W, then UpdateWQ2FromXY; d3XSec_dxdydt_E updates x/y/t without clearing stored W.',native_calls=native.calls,reused=native.cached))
  print(json.dumps(dict(history_dependence_confirmed=found,checks=checks),indent=2),flush=True)
if __name__=='__main__':main()
