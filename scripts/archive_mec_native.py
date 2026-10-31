#!/usr/bin/env python3
"""Lossless raw-attempt compaction; native canonical caches/receipts unchanged."""
import argparse,fcntl,gzip,hashlib,json,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def compact(path,directory,manifest,records):
    archive=path.with_name(path.name+'.gz');rawhash=sha(path);size=path.stat().st_size
    temporary=archive.with_name(archive.name+'.tmp')
    with path.open('rb') as source,temporary.open('wb') as target,gzip.GzipFile(fileobj=target,mode='wb',mtime=0,compresslevel=6) as stream:
        while chunk:=source.read(1024*1024):stream.write(chunk)
    with gzip.open(temporary,'rb') as stream:roundtrip=hashlib.file_digest(stream,'sha256').hexdigest()
    assert roundtrip==rawhash,'Lossless verification failed; raw file preserved'
    temporary.replace(archive)
    records[str(path.relative_to(directory))]=dict(raw_sha256=rawhash,raw_bytes=size,gzip_path=str(archive.relative_to(directory)),gzip_sha256=sha(archive),gzip_bytes=archive.stat().st_size,roundtrip_verified=True)
    tmp=manifest.with_suffix('.tmp');tmp.write_text(json.dumps(records,indent=2,sort_keys=True)+'\n');tmp.replace(manifest)
    path.unlink()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('directories',nargs='+',type=Path)
    ap.add_argument('--batch-files',type=int,default=30);ap.add_argument('--batch-seconds',type=float,default=15.)
    args=ap.parse_args()
    if args.batch_files<1 or not 1<=args.batch_seconds<=30:ap.error('Require positive file count and 1–30 seconds per batch')
    done=0;start=time.monotonic()
    for directory in args.directories:
        manifest=directory/'raw-archive.json';records=json.loads(manifest.read_text()) if manifest.exists() else {}
        paths=sorted(p for p in (directory/'cache').glob('*-attempt-*/*') if p.name in ('input.txt','native.jsonl','stdout.log'))
        group_done=0
        while group_done<len(paths):
            stop=threading.Event()
            def waiting():
                while not stop.wait(15):print(f'MEC raw archive waiting for shared slot: {directory.name}, {group_done}/{len(paths)} remaining-profile files complete',flush=True)
            print(f'MEC raw archive queued: {directory.name}, {len(paths)-group_done} files remaining',flush=True)
            threading.Thread(target=waiting,daemon=True).start()
            with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX);stop.set();batch_start=time.monotonic();batch_done=0
                while group_done<len(paths):
                    compact(paths[group_done],directory,manifest,records)
                    done+=1;group_done+=1;batch_done+=1
                    if batch_done>=args.batch_files or time.monotonic()-batch_start>=args.batch_seconds:break
                print(f'MEC raw archive batch: {batch_done} files in {time.monotonic()-batch_start:.1f}s; {directory.name} {group_done}/{len(paths)}; {done} newly compacted total',flush=True)
            # Darwin flock is not FIFO; allow another already-queued worker in.
            time.sleep(2.)
        print(f'MEC raw archive complete {directory.name}: {len(records)} verified files',flush=True)
    print(f'MEC archive finished {done} newly compacted files in {time.monotonic()-start:.1f}s',flush=True)
if __name__=='__main__':main()
