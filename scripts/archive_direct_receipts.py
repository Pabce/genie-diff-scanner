#!/usr/bin/env python3
"""Version lossless compressed native receipts without changing live caches.

Large native requests repeat every node in their immutable JSON receipt. Keep
the live receipt for exact resume, but version its byte-identical gzip archive.
Use --restore after checkout to recreate absent original receipts. Never replace
an existing receipt with different content. Normalized output payloads stay intact.
"""
import argparse,fcntl,gzip,hashlib,json,os,shutil,threading,time
from pathlib import Path
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def restore(output):
    manifest=json.loads((output/'receipt-archive.json').read_text())
    for name,entry in manifest['entries'].items():
        destination=output/name;archive=output/entry['archive']
        assert sha(archive)==entry['archive_sha256'],archive
        if destination.exists():
            assert sha(destination)==entry['original_sha256'],destination
            continue
        temporary=destination.with_name(destination.name+'.restore.tmp');destination.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(archive,'rb') as source,temporary.open('wb') as target:shutil.copyfileobj(source,target,1024*1024)
        assert sha(temporary)==entry['original_sha256'],temporary
        if destination.exists():raise RuntimeError('Receipt appeared concurrently: '+str(destination))
        temporary.replace(destination);print('Restored verified native receipt '+name,flush=True)


def archive(output,lock):
    manifest_path=output/'receipt-archive.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(policy='Original live cache receipts retained; gzip is byte-identical versioned representation',entries={})
    files=sorted((output/'cache').glob('*.json'))
    for index,path in enumerate(files):
        if index and index%8==0:
            fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2.);print('Receipt archiver yielding shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
        key=str(path.relative_to(output));digest=sha(path);dest=path.with_name(path.stem+'.receipt.json.gz')
        if not dest.exists():
            temporary=dest.with_name(dest.name+'.tmp')
            with path.open('rb') as source,temporary.open('wb') as target:
                with gzip.GzipFile(filename='',mode='wb',fileobj=target,compresslevel=6,mtime=0) as packed:shutil.copyfileobj(source,packed,1024*1024)
            temporary.replace(dest)
        with gzip.open(dest,'rb') as source:assert hashlib.file_digest(source,'sha256').hexdigest()==digest,dest
        entry=dict(original_sha256=digest,original_bytes=path.stat().st_size,archive=str(dest.relative_to(output)),archive_sha256=sha(dest),archive_bytes=dest.stat().st_size)
        if key in manifest['entries']:assert manifest['entries'][key]==entry,key
        manifest['entries'][key]=entry;atomic_json(manifest_path,manifest)
        print(f'Verified compressed receipt {index+1}/{len(files)}: {path.name}',flush=True)
    # The cache originals remain available locally. A checkout restores them
    # explicitly from the manifest before trying to resume native configurations.
    ignore=output/'.gitignore';line='/cache/*.json\n'
    text=ignore.read_text() if ignore.exists() else ''
    if line not in text:ignore.write_text(text+('' if not text or text.endswith('\n') else '\n')+line)
    instructions=output/'RECEIPTS.md'
    instructions.write_text('Native request receipts are versioned as lossless gzip archives. Original live\ncache JSON files are retained locally and ignored by Git. Normalized outputs and\nraw-attempt archives are unchanged. To restore absent receipts after checkout:\n\n```sh\n.venv/bin/python scripts/archive_direct_receipts.py --restore '+str(output.relative_to(ROOT))+'\n```\n\nThe restore verifies archive and original byte hashes and refuses divergent files.\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('outputs',nargs='+',type=Path);ap.add_argument('--restore',action='store_true');args=ap.parse_args()
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('Native receipt archive waiting/running; per-file manifests checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        for item in args.outputs:
            output=item.resolve()
            if args.restore:restore(output);continue
            with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
                print('Receipt archive waiting for shared slot: '+str(output),flush=True);fcntl.flock(lock,fcntl.LOCK_EX);archive(output,lock)
            time.sleep(2.)
    finally:stop.set()


if __name__=='__main__':main()
