#!/usr/bin/env python3
"""Resume two audited unchanged native qualifiers with bounded lock batches.

Only their calls on the identified shared-lock inode are intercepted. Driver
release() sleeps are suppressed solely while a physical lock is retained;
all unrelated locks/sleeps are unchanged. An in-flight phase is never cut off.
This wrapper does not stop any existing worker or alter scientific drivers.
"""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,runpy,sys,time
ROOT=Path(__file__).resolve().parents[1]
ALLOWED=tuple(ROOT/'audit/full-port-execution-2026-10-31'/p for p in (
    'dark-neutrino/integral-coordinates-v1/run.py',
    'dark-electron/total-coordinates-v1/run.py'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


class BoundedFlock:
    def __init__(self,driver,lock_path,flock,sleep,clock=time.monotonic):
        self.driver=str(Path(driver).resolve());self.path=Path(lock_path).resolve()
        st=self.path.stat();self.inode=(st.st_dev,st.st_ino)
        self.original_flock=flock;self.original_sleep=sleep;self.clock=clock
        self.fd=None;self.held=False;self.pending=False;self.started=0.;self.phases=0
        self.events=[];self.suppressed_sleeps=0;self.suppressed_releases=0

    def matches(self,file):
        fd=file if isinstance(file,int) else file.fileno()
        try:st=os.fstat(fd)
        except OSError:return False
        return (st.st_dev,st.st_ino)==self.inode

    def event(self,reason):
        r=dict(phases=self.phases,seconds=self.clock()-self.started,reason=reason)
        self.events.append(r);print('Bounded native qualifier lock yielded',r,flush=True)

    def flock(self,file,operation):
        caller=sys._getframe(1)
        if str(Path(caller.f_code.co_filename).resolve())!=self.driver or not self.matches(file):
            return self.original_flock(file,operation)
        fd=file if isinstance(file,int) else file.fileno()
        if self.fd is not None and fd!=self.fd:
            return self.original_flock(file,operation)
        if operation==fcntl.LOCK_EX:
            if self.pending:
                if not self.held or fd!=self.fd or caller.f_code.co_name!='release':raise RuntimeError('Unexpected retained-lock reacquisition')
                self.pending=False;return None
            if self.held:raise RuntimeError('Unexpected nested shared-lock acquisition')
            value=self.original_flock(file,operation);self.fd=fd;self.held=True;self.started=self.clock();self.phases=0;return value
        if operation==fcntl.LOCK_UN:
            if not self.held or self.pending or fd!=self.fd or caller.f_code.co_name!='release':raise RuntimeError('Unexpected shared-lock release protocol')
            self.phases+=1
            if self.phases<3 and self.clock()-self.started<15:
                self.pending=True;self.suppressed_releases+=1;return None
            value=self.original_flock(file,operation);self.held=False;self.event('phase/time bound');return value
        raise RuntimeError('Unaudited shared-lock operation')

    def sleep(self,seconds):
        caller=sys._getframe(1)
        if self.pending and self.held and seconds==2 and caller.f_code.co_name=='release' and str(Path(caller.f_code.co_filename).resolve())==self.driver:
            self.suppressed_sleeps+=1;return None
        return self.original_sleep(seconds)

    def finish(self):
        if self.held:
            # The audited driver owns the file context. Closing it automatically
            # releases flock; never operate on a closed or reused unrelated fd.
            if self.matches(self.fd):
                self.original_flock(self.fd,fcntl.LOCK_UN);reason='wrapper cleanup of still-open shared fd'
            else:reason='driver file context closed; automatic unlock'
            self.held=False;self.pending=False;self.event(reason)


def atomic(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--driver',required=True,type=Path);parser.add_argument('--receipt-dir',required=True,type=Path);a=parser.parse_args()
    driver=a.driver.resolve()
    if driver not in ALLOWED:raise ValueError('Only the two audited checkpoint-reusing dark-sector drivers are allowed; Pais is excluded')
    original_identity=driver.parent/'identity.json'
    if not original_identity.exists():raise ValueError('Existing scientific identity required; this wrapper only resumes an initialized driver')
    sources=json.loads(original_identity.read_text());assert str(driver) in sources and all(sha(p)==h for p,h in sources.items())
    text=driver.read_text();protocol='def release():fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2);fcntl.flock(lock,fcntl.LOCK_EX)'
    if text.count(protocol)!=1 or "if meta.exists():assert sha(arr)==read(meta)['sha256']" not in text:raise ValueError('Driver release/cache protocol differs from reviewed form')
    nominal={}
    for arr in driver.parent.glob('*-nominal.npz'):
        meta=arr.with_suffix('.json');record=json.loads(meta.read_text());assert sha(arr)==record['sha256'];nominal[str(meta)]=sha(meta);nominal[str(arr)]=sha(arr)
    if not nominal:raise ValueError('At least one verified completed nominal array is required before resume')
    out=a.receipt_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    identity=dict(driver=str(driver),driver_sha256=sha(driver),processing_identity=str(original_identity),processing_identity_sha256=sha(original_identity),processing_sources=sources,completed_nominal_files=nominal,wrapper_sha256=sha(__file__),shared_lock=str(ROOT/'out/full-port-heavy.lock'),max_phases=3,max_seconds_before_starting_next_phase=15,limitation='An existing phase may exceed15s; no native/JAX phase is interrupted. Only shared-lock fd operations and the paired driver release sleep are intercepted.')
    ip=out/'identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity
    atomic(ip,identity);original_flock=fcntl.flock;original_sleep=time.sleep;manager=BoundedFlock(driver,ROOT/'out/full-port-heavy.lock',original_flock,original_sleep);start=time.monotonic();code=0
    try:
        fcntl.flock=manager.flock;time.sleep=manager.sleep;sys.argv=[str(driver)];runpy.run_path(str(driver),run_name='__main__')
    except BaseException:
        code=1;raise
    finally:
        fcntl.flock=original_flock;time.sleep=original_sleep;manager.finish()
        unchanged=sha(driver)==identity['driver_sha256'] and sha(original_identity)==identity['processing_identity_sha256'] and all(sha(p)==h for p,h in sources.items()) and all(sha(p)==h for p,h in nominal.items())
        atomic(out/'result.json',dict(returncode=code,identities_unchanged=unchanged,seconds=time.monotonic()-start,batches=manager.events,suppressed_releases=manager.suppressed_releases,suppressed_sleeps=manager.suppressed_sleeps,identity=identity))
        if not unchanged:raise RuntimeError('Scientific identity or previously completed nominal cache changed')


if __name__=='__main__':main()
