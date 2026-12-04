#!/usr/bin/env python3
"""Canonical, resumable evidence archive; retain raw attempt duplicates locally."""
import argparse,gzip,hashlib,json,os,time
from pathlib import Path
from validate_dark_dis_integrals import slot,ROOT
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();base=a.base.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    assert json.loads((base/'seal-v1/seal.json').read_text())['passed'];campaign=base/'native-xml-12-20-v1';selected=[]
    for p in campaign.glob('*'):
        if p.is_file() and p.suffix in ('.json','.npz'):selected.append((p,False))
    selected.extend((p,False) for p in (campaign/'native').glob('*.json'))
    selected.extend((p,False) for p in (campaign/'native/cache').glob('*.json.gz'))
    selected.extend((p,True) for p in (campaign/'native/cache').glob('*.json'))
    for folder in ('isolated-v2','tests-v1','seal-v1'):
        selected.extend((p,False) for p in (base/folder).glob('*') if p.is_file() and p.suffix in ('.json','.npz'))
    for folder in ('pilot-v1','pilot-12-20-v1'):
        # Preserve failed/passed refinement metadata and operator arrays without
        # copying the redundant pilot native density attempts and request cache.
        selected.extend((p,False) for p in (base/folder).glob('*') if p.is_file() and (p.name in ('identity.json','summary.json','processing-config.json') or '-order' in p.name or '-refinement.json' in p.name))
    selected=sorted(set(selected),key=lambda z:str(z[0]));records=[]
    for start in range(0,len(selected),20):
        with slot(f'Canonical darkfinite evidence {start}/{len(selected)} files'):
            for path,compress in selected[start:start+20]:
                relative=path.relative_to(base);target=out/'files'/relative
                if compress:target=target.with_name(target.stem+'.receipt'+target.suffix+'.gz')
                target.parent.mkdir(parents=True,exist_ok=True);original_hash=sha(path)
                if target.exists():
                    if compress:assert hashlib.sha256(gzip.decompress(target.read_bytes())).hexdigest()==original_hash
                    else:assert sha(target)==original_hash
                else:
                    if compress:
                        tmp=target.with_suffix(target.suffix+'.tmp');tmp.write_bytes(gzip.compress(path.read_bytes(),compresslevel=6,mtime=0));tmp.replace(target)
                    else:os.link(path,target)
                records.append(dict(original=str(path.relative_to(ROOT)),source_sha256=original_hash,source_bytes=path.stat().st_size,stored=str(target.relative_to(out)),encoding='gzip_original' if compress else 'verbatim',stored_sha256=sha(target),stored_bytes=target.stat().st_size))
            atomic_json(out/'progress.json',dict(complete=False,completed=len(records),required=len(selected),original_bytes=sum(r['source_bytes'] for r in records),stored_bytes=sum(r['stored_bytes'] for r in records)))
            print(f'Canonical darkfinite saved {len(records)}/{len(selected)}',flush=True)
        time.sleep(.2)
    manifest=dict(complete=True,source_base=str(base),files=records,source_bytes=sum(r['source_bytes'] for r in records),stored_bytes=sum(r['stored_bytes'] for r in records),excluded='Allnative/cache/*-attempt-*/ input/raw/stdoutduplicates and operational logs retained locally; no deletions. External licensed PDF asset/native runtime excluded, hash identities retained.',restoration='For each member verify stored_sha256, decompress gzip_original members or read verbatim members, verify source_sha256, restore to repository-relative original. This recreates canonical original receipt/node paths without native execution.')
    atomic_json(out/'manifest.json',manifest);print(dict(complete=True,files=len(records),source_bytes=manifest['source_bytes'],stored_bytes=manifest['stored_bytes']),flush=True)

if __name__=='__main__':main()
