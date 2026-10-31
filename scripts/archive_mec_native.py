#!/usr/bin/env python3
"""Lossless raw-attempt compaction; native canonical caches/receipts unchanged."""
import argparse,fcntl,gzip,hashlib,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('directories',nargs='+',type=Path);args=ap.parse_args();done=0;start=time.monotonic()
    for directory in args.directories:
        manifest=directory/'raw-archive.json';records=json.loads(manifest.read_text()) if manifest.exists() else {}
        paths=sorted(p for p in (directory/'cache').glob('*-attempt-*/*') if p.name in ('input.txt','native.jsonl','stdout.log'))
        group_done=0
        for path in paths:
            # Yield between files so numerical pilots can take bounded slots.
            with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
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
            done+=1;group_done+=1
            if done%30==0:print(f'MEC raw archive {group_done}/{len(paths)} files in current group ({done} newly compacted total); {time.monotonic()-start:.1f}s; {directory.name}',flush=True)
        print(f'MEC raw archive complete {directory.name}: {len(records)} verified files',flush=True)
    print(f'MEC archive finished {done} newly compacted files in {time.monotonic()-start:.1f}s',flush=True)
if __name__=='__main__':main()
