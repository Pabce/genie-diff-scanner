"""Lossless streaming archive for completed development-oracle attempt files.

Call after a batch has completed, under its caller's resource lock. Immutable
normalized cache payloads/receipts are untouched. A verified manifest checkpoint
precedes removal of a redundant uncompressed raw file.
"""
import gzip,hashlib,json,shutil
from pathlib import Path
from genie_diff_scanner.inventory.native import atomic_json

def file_hash(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def archive_completed(output):
 output=Path(output);manifest=output/'raw-archive.json'
 record=json.loads(manifest.read_text()) if manifest.exists() else {'entries':{}}
 for attempt in sorted((output/'cache').glob('*-attempt-*')):
  changed=False
  for name in ('input.txt','native.jsonl','stdout.log'):
   path=attempt/name
   if not path.exists():continue
   key=str(path.relative_to(output));dest=path.with_name(path.name+'.gz');digest=file_hash(path);size=path.stat().st_size
   if not dest.exists():
    temp=dest.with_name(dest.name+'.tmp')
    with path.open('rb') as source,temp.open('wb') as raw:
     with gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=6,mtime=0) as packed:shutil.copyfileobj(source,packed,1024*1024)
    temp.replace(dest)
   with gzip.open(dest,'rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest,('Archive roundtrip',key)
   entry={'original_sha256':digest,'original_bytes':size,'archive':str(dest.relative_to(output)),'archive_sha256':file_hash(dest),'archive_bytes':dest.stat().st_size}
   if key in record['entries']:assert record['entries'][key]==entry,('Archive identity changed',key)
   record['entries'][key]=entry;atomic_json(manifest,record);path.unlink();changed=True
  if changed:print('Verified lossless raw archive '+attempt.name,flush=True)
 return record
