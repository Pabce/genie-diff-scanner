#!/usr/bin/env python3
"""Run the additional microscopic finite-bin qualifier with bounded phases.

Scientific drivers, request identities, native binaries and every checkpoint
remain unchanged. This separately identified orchestration only amortizes
requeue/handoff overhead across at most three already bounded phases.
"""
from pathlib import Path
import argparse,hashlib,json,runpy,sys,time
from genie_diff_scanner.inventory.native import atomic_json
import validate_coherent_ar_dependencies as scheduling
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
OriginalSlot=scheduling.Slot
class Batch:
    def __init__(self):self.slot=None;self.started=0.;self.phases=0;self.events=[];self.active=False
    def release(self,reason):
        if self.slot is None:return
        event=dict(phases=self.phases,seconds=time.monotonic()-self.started,reason=reason)
        slot,self.slot=self.slot,None;slot.__exit__(None,None,None);self.events.append(event)
        print('QE integral batch yielded',event,flush=True)
    def enter(self):
        if self.active:raise RuntimeError('Nested scientific phases are not supported')
        if self.slot is not None and (self.phases>=3 or time.monotonic()-self.started>=15):self.release('batch bound')
        if self.slot is None:
            slot=OriginalSlot();slot.__enter__();self.slot=slot;self.started=time.monotonic();self.phases=0
        self.active=True
    def leave(self,*exc):
        self.active=False;self.phases+=1
        if exc[0] is not None or self.phases>=3 or time.monotonic()-self.started>=15:self.release('exception' if exc[0] else 'batch bound')
manager=Batch()
class ShortSlot:
    def __enter__(self):manager.enter()
    def __exit__(self,*exc):manager.leave(*exc)
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--driver',required=True,type=Path);ap.add_argument('--receipt-dir',required=True,type=Path);ap.add_argument('arguments',nargs=argparse.REMAINDER);args=ap.parse_args()
    driver=args.driver.resolve();allowed={ROOT/'scripts'/name for name in ('qualify_qel_crpa_integrals_expanded.py',)}
    if driver not in allowed:raise ValueError('Only audited bounded integral FD qualifiers allowed')
    argv=args.arguments[1:] if args.arguments[:1]==['--'] else args.arguments
    if '--out' not in argv:raise ValueError('Existing exact checkpoint directory required')
    out=Path(argv[argv.index('--out')+1]).resolve();checkpoint=out/'processing-identity.json'
    pilot=Path(argv[argv.index('--pilot')+1]).resolve();summary=json.loads((pilot/'summary.json').read_text());assert summary['passed']
    pid=json.loads((pilot/'processing-identity.json').read_text());assert all(sha(p)==h for p,h in pid['sources'].items())
    identity=dict(driver=str(driver),driver_sha256=sha(driver),arguments=argv,pilot_summary_sha256=sha(pilot/'summary.json'),pilot_identity_sha256=sha(pilot/'processing-identity.json'),wrapper_sha256=sha(__file__),slot_source_sha256=sha(scheduling.__file__),max_phases=3,max_batch_seconds=15,limitations='A phase already in progress retains its original timeout; 15 s prevents starting a further phase, not interrupting scientific work.')
    dest=args.receipt_dir.resolve();dest.mkdir(parents=True,exist_ok=True);ip=dest/'identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity
    atomic_json(ip,identity);code=0;start=time.monotonic();scheduling.Slot=ShortSlot;sys.argv=[str(driver),*argv]
    try:runpy.run_path(str(driver),run_name='__main__')
    except BaseException:
        code=1;raise
    finally:
        manager.release('driver completion');assert sha(driver)==identity['driver_sha256'] and sha(pilot/'summary.json')==identity['pilot_summary_sha256'] and sha(pilot/'processing-identity.json')==identity['pilot_identity_sha256'];assert not checkpoint.exists() or json.loads(checkpoint.read_text())['sources'][str(driver)]==sha(driver);atomic_json(dest/'result.json',dict(returncode=code,seconds=time.monotonic()-start,batches=manager.events,identity=identity))
if __name__=='__main__':main()
