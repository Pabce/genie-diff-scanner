#!/usr/bin/env python3
"""Isolate native DIS total-path flags before implementing a compatible total."""
import argparse,fcntl,threading,json
from pathlib import Path
import numpy as np
from validate_dis_general import ROOT,GENIE,source_files
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve()
 sources=[p for p in source_files() if p.name not in ('dis_general.cxx','dis_general-build-command.json')]
 sources += [ROOT/'reference/dis_total_contract.cxx',ROOT/'out/reference/dis_total_contract-build-command.json',ROOT/'scripts/direct_native_campaign.py']
 sources += [GENIE/'src'/s for s in ('Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Utils/XSecSplineList.cxx')]
 native=DirectCampaign(out,ROOT/'out/reference/dis_total_contract',sources,genie=GENIE,native_profile='fresh_process_explicit_skip_process_and_no_nuclear_bits; optional_fresh_DISXSec_total')
 branches=[(1000060120,2212,11,0),(1000260560,2112,-11,0),(1000180400,2112,13,0),(1000822080,2212,-15,0),(1000060120,2212,14,1),(1000060120,2112,-14,1),(1000060120,2212,14,2),(1000060120,2112,-14,2)]
 rows=[]
 for t,h,p,c in branches:
  for nonuc,skip in ((0,0),(1,0),(0,1),(1,1)):
   rows.append([t,h,p,c,100.,.12,.6,0,0,0,nonuc,.938272081 if h==2212 else .939565413,skip,0])
 raw=native('QPM',rows);checks=[]
 for index,branch in enumerate(branches):
  normal,no_nuc,skip,both=raw[1+4*index:5+4*index];em=branch[3]==0
  if em:
   assert normal['charm_value']==0 and not normal['charm_valid_process']
   assert both['charm_value']>0 and both['charm_valid_process']
   expected=max(0.,no_nuc['value']-both['charm_value'])
   np.testing.assert_allclose(both['value'],expected,rtol=5e-13,atol=1e-26)
  else:
   np.testing.assert_allclose(both['value'],no_nuc['value'],rtol=5e-13,atol=1e-26)
  assert normal['value']!=no_nuc['value'],'Nuclear factor should be exercised by this fixture'
  checks.append({'branch':branch,'normal':normal['value'],'no_nuclear':no_nuc['value'],'both_flags':both['value'],'charm_with_skip':both['charm_value'],'em_charm_activated':em})
  atomic_json(out/'progress.json',checks)
  print('Native total flag behavior verified '+str(branch),flush=True)
 atomic_json(out/'summary.json',dict(passed=True,checks=checks,rows=rows,native_identity=native.identity_hash,native_new=native.calls,native_cached=native.cached,
  scope='Native differential behavior under flags set by fresh DISXSec::Integral. No numerical total or pure-kernel qualification.',
  conclusion='No-nuclear flag disables the nuclear structure factor. Skip-process enables nonzero nested Aivazis EM charm subtraction; weak/NC direct density unchanged by skip alone.',
  sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'reference/dis_total_contract.cxx',ROOT/'scripts/direct_native_campaign.py')}))

if __name__=='__main__':
 stop=threading.Event()
 def pulse():
  while not stop.wait(15): print('DIS native total-contract check waiting/running',flush=True)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
   print('DIS total-contract check waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
 finally:stop.set()
