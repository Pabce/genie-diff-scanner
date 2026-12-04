#!/usr/bin/env python3
"""Separate native current-state y/Q2/t adaptive diagnostic, with explicit caps."""
import argparse,json,time
from pathlib import Path
from direct_native_campaign import DirectCampaign,sha
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')

def campaign(out):
 paths=[ROOT/'reference/diffractive_rein_integral.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/diffractive-rein-integral-build-command.json']
 paths += [GENIE/'src'/p for p in ('Physics/Diffractive/XSection/ReinDFRPXSec.cxx','Physics/Diffractive/XSection/DFRXSec.cxx','Framework/Utils/HadXSUtils.cxx','Framework/Utils/HadXSUtils.h','Framework/EventGen/XSecAlgorithmI.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/Interaction.cxx','Framework/Interaction/Kinematics.cxx','Framework/Interaction/InitialState.cxx','Framework/Interaction/Target.cxx','Framework/Utils/KineUtils.cxx','Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Conventions/Constants.h','Framework/Conventions/Controls.h','Framework/Conventions/Units.h')]
 return DirectCampaign(out,ROOT/'out/reference/diffractive_rein_integral',paths,genie=GENIE,timeout=180,native_profile='separate_ReinDFR_current_state_yQ2t_adaptive;explicit_UpdateWQ2_before_XSec;positive_Epi_tcap_restriction;inner_pion_panels;abs1e-14_scaled;error_status_NEval_and_cap;not_default_DFRXSec')

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'reference/diffractive_rein_integral.cxx']};identity=out/'source-identity.json'
 if identity.exists():assert json.loads(identity.read_text())==sources
 atomic_json(identity,sources);start=time.monotonic();results=[]
 with Slot():native=campaign(out)
 for tol in (1e-4,1e-6):
  with Slot():
   result=native('ReinDFR',[[14,1,3.,tol,2000000,0.,3]])[1]
   results.append(result);atomic_json(out/'progress.json',results)
   assert result['status']==0 and result['evaluations']<result['cap'],result
   assert all(p['status']==0 and p['evaluations']<p['cap'] for p in result['panels']),result
   assert result['value']>0 and result['error']>=0
   print('DFR separate adaptive',tol,result['value'],result['error'],result['evaluations'],result['native_xsec_calls'],flush=True)
 assert sources=={k:sha(ROOT/k) for k in sources}
 atomic_json(out/'summary.json',dict(passed_native_status_checks=True,qualified=False,scope='Independent native current-state adaptive pilot; no total XML derivative or pure-rule promotion',sources=sources,results=results,relative_refinement=abs(results[-1]['value']-results[-2]['value'])/abs(results[-1]['value']),seconds=time.monotonic()-start))
if __name__=='__main__':main()
