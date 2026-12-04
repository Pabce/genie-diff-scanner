#!/usr/bin/env python3
"""Observe ROOT status for the same fresh DIS integration setup; no promotion."""
import argparse,fcntl,threading
from pathlib import Path
from validate_dis_general import ROOT,GENIE,source_files
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve()
 paths=[p for p in source_files() if p.name not in ('dis_general.cxx','dis_general-build-command.json')]
 paths += [ROOT/'reference/dis_total_status.cxx',ROOT/'out/reference/dis_total_status-build-command.json',ROOT/'scripts/direct_native_campaign.py']
 paths += [GENIE/'src'/p for p in ('Physics/XSectionIntegration/GSLXSecFunc.cxx','Physics/XSectionIntegration/GSLXSecFunc.h','Framework/Utils/XSecSplineList.cxx','Framework/EventGen/XSecAlgorithmI.h','Physics/XSectionIntegration/XSecIntegratorI.h')]
 paths += [Path('/opt/homebrew/Cellar/root/6.40.00/include/root/Math')/p for p in ('IntegratorMultiDim.h','AdaptiveIntegratorMultiDim.h')]
 native=DirectCampaign(out,ROOT/'out/reference/dis_total_status',paths,genie=GENIE,timeout=180,native_profile='observer_of_fresh_DISXSec_setup; explicit_skip_and_no_nuclear_bits; ROOT_status_error_and_evaluations; no_spline_cache')
 records=[]
 for current,probe in ((0,11),(1,14),(2,14)):
  for mode in (1,2,3):
   row=[1000060120,2212,probe,current,10.,.12,.6,0,0,0,0,.938272081,0,mode]
   overrides={} if mode==1 else {'integrator:gsl-relative-tolerance':1e-8}
   raw=native('QPM',[row],overrides);result=raw[1];records.append(dict(current=current,mode=mode,overrides=overrides,**result));atomic_json(out/'progress.json',records)
   print(f"Observed current{current} mode{mode}: total={result['total']:.12g}, status={result['integration_status']}, error={result['absolute_error']:.3g}, evaluations={result['evaluations']}",flush=True)
 atomic_json(out/'summary.json',dict(completed=True,qualified=False,profiles=records,native_identity=native.identity_hash,scope='Diagnostic of native numerical integration including failed statuses; not a pure-total qualification',sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'reference/dis_total_status.cxx')}))

if __name__=='__main__':
 stop=threading.Event()
 def pulse():
  while not stop.wait(15):print('DIS integrator-status diagnosis waiting/running; prior configurations saved',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
   print('DIS integrator-status diagnosis waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
 finally:stop.set()
