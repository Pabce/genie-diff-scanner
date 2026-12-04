#!/usr/bin/env python3
"""Record default and explicitly scaled-absolute-tolerance fresh native totals."""
import argparse,fcntl,threading
from pathlib import Path
import numpy as np
from validate_dis_general import ROOT,GENIE,source_files
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve()
 sources=[p for p in source_files() if p.name not in ('dis_general.cxx','dis_general-build-command.json')]
 sources += [ROOT/'reference/dis_total_native.cxx',ROOT/'out/reference/dis_total_native-build-command.json',ROOT/'scripts/direct_native_campaign.py']
 sources += [GENIE/'src'/p for p in ('Physics/XSectionIntegration/GSLXSecFunc.cxx','Physics/XSectionIntegration/GSLXSecFunc.h','Framework/Utils/XSecSplineList.cxx','Framework/EventGen/XSecAlgorithmI.h','Physics/XSectionIntegration/XSecIntegratorI.h')]
 native=DirectCampaign(out,ROOT/'out/reference/dis_total_native',sources,genie=GENIE,timeout=180,native_profile='fresh_DISXSec_total; empty_spline_list; bare_precalc_false; default_or_explicit_density_scale_reducing_absolute_tolerance')
 records=[]
 for current,probe in ((0,11),(1,14),(2,14)):
  base=[1000060120,2212,probe,current,10.,.12,.6,0,0,0,0,.938272081,0,1]
  row1=list(base);row1[9]=1
  default=native('QPM',[base,row1]);a,b=default[1:];assert a['total']>0;np.testing.assert_array_equal(a['total'],b['total'])
  assert default[0]['empty_spline_list'] and not default[0]['bare_xsec_precalc']
  refined=[]
  for mode in (2,3):
   row=list(base);row[-1]=mode
   raw=native('QPM',[row],{'integrator:gsl-relative-tolerance':1e-8})
   assert raw[0]['integrator_registry']['gsl-relative-tolerance']['value']==1e-8
   refined.append(raw[1]['total']);assert raw[1]['integration_scale']==(1e6 if mode==2 else 1e9)
   atomic_json(out/f'current-{current}-progress.json',{'default':a,'refined':refined})
  relative=abs(refined[1]-refined[0])/abs(refined[1]);record={'current':current,'probe':probe,'row':base,'default_total':a['total'],'caller_assume_free_total':b['total'],'scaled_total_1e6':refined[0],'scaled_total_1e9':refined[1],'scaled_relative_difference':relative,'scaled_refinement_gate':3e-6,'default_relative_difference':abs(a['total']-refined[1])/abs(refined[1])}
  records.append(record);atomic_json(out/'progress.json',records)
  assert relative<3e-6,('Native scaled-total refinement',record)
  print('Native total profile passed current '+str(current),flush=True)
 atomic_json(out/'summary.json',dict(passed=True,profiles=records,native_identity=native.identity_hash,native_new=native.calls,native_cached=native.cached,
  scope='Independent native total numerical profiles and control-bit copy proof; pure total comparison still required',
  sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'reference/dis_total_native.cxx')}))

if __name__=='__main__':
 stop=threading.Event()
 def pulse():
  while not stop.wait(15):print('Native DIS total pilot waiting/running; completed native configurations checkpointed',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
   print('Native DIS total pilot waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
 finally:stop.set()
