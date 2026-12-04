#!/usr/bin/env python3
"""Export any installed GENIE tune via its native configuration resolver."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import time
from genie_diff_scanner.parameters.catalogue import build,source_reads

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tune', required=True)
    parser.add_argument('--generator-list', default='Default')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    genie = Path(os.environ['GENIE']).resolve()
    binary = ROOT/'out/reference/export_genie_catalogue'
    # Preserve and record overlays; no G21 assumptions, Q2 override or probe.
    roots = [genie/'config']
    for variable in ('GXMLPATH','GXMLPATHS','GALGCONF'):
        roots += [Path(os.path.expandvars(p)).expanduser() for p in re.split('[:;,]', os.environ.get(variable, '')) if p]
    if os.environ.get('GENIE_REWEIGHT'):
        roots.append(Path(os.environ['GENIE_REWEIGHT'])/'config')
    files = sorted({p.resolve() for root in roots if root.is_dir() for p in root.rglob('*.xml')})
    # Master files can point at nonstandard names or relative subdirectories.
    import xml.etree.ElementTree as ET
    names = {p.name for p in files}
    for path in files:
        if 'master_config' in path.name:
            names.update((e.text or '').strip() for e in ET.parse(path).getroot().findall('config'))
    matrix_inputs={}
    for path in files:
        try:tree=ET.parse(path)
        except ET.ParseError:continue  # separately reported in the XML inventory
        for param in tree.getroot().iter('param'):
            if param.get('importfile')=='true' and param.get('type','').startswith('mat-'):
                asset=genie/(param.text or '').strip()
                matrix_inputs[str(asset)]=sha(asset) if asset.is_file() else None
    identity = dict(tune=args.tune, generator_list=args.generator_list,
                    environment={k:os.environ.get(k) for k in ('GENIE','GXMLPATH','GXMLPATHS','GALGCONF','GENIE_REWEIGHT','GUSERPHYSOPT','GENIE_PDG_TABLE')},
                    binary=sha(binary), sources={str(p):sha(p) for p in [Path(__file__),ROOT/'reference/export_genie_catalogue.cxx',ROOT/'reference/catalogue_json.h',ROOT/'src/genie_diff_scanner/parameters/catalogue.py']},
                    xml_candidates={str(p):sha(p) for p in files},
                    libraries={str(p):sha(p) for p in sorted((genie/'lib').glob('*')) if p.is_file() and p.suffix in ('.so','.dylib')})
    if matrix_inputs:identity['xml_matrix_inputs']=matrix_inputs
    out = args.output.resolve()
    if out.exists():
        def native_identity(value):
            return dict(value, sources={k:v for k,v in value['sources'].items() if not k.endswith('.py')})
        if not args.resume or native_identity(json.loads((out/'identity.json').read_text())) != native_identity(identity):
            parser.error('Existing output: use matching --resume or a fresh directory')
    else:
        out.mkdir(parents=True)
        write(out/'identity.json', identity)
    rawpath, receipt = out/'native.json', out/'native-receipt.json'
    if receipt.exists():
        if sha(rawpath) != json.loads(receipt.read_text())['sha256']:
            raise RuntimeError('Invalid native checkpoint')
        print('Reusing verified native configuration checkpoint', flush=True)
    else:
        if rawpath.exists() or (out/'native.log').exists():
            raise RuntimeError('Unreceipted native output; inspect preserved artifacts and use a fresh directory')
        (out/'xml-names.txt').write_text('\n'.join(sorted(names))+'\n')
        command=[str(binary),str(rawpath),args.tune,args.generator_list,str(out/'xml-names.txt')]
        start=time.monotonic()
        print(f'Resolving {args.tune} / {args.generator_list} with GENIE',flush=True)
        with (out/'native.log').open('w') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            while True:
                try:
                    code=process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    print(f'Native resolution running: {time.monotonic()-start:.0f}s; log {out / "native.log"}',flush=True)
        if code:
            raise RuntimeError(f'Native resolution failed ({code}); inspect {out / "native.log"}')
        json.loads(rawpath.read_text())
        write(receipt, dict(command=command, seconds=time.monotonic()-start, sha256=sha(rawpath)))
    raw=json.loads(rawpath.read_text())
    write(out/'processing-identity.json',identity['sources'])
    print('Mapping XML declarations and native precedence',flush=True)
    catalogue=build(raw)
    # All source families, not the earlier curated G21 file list. Lexical only.
    reads=[]
    source_hashes={}
    for path in sorted((genie/'src').rglob('*')):
        if path.suffix in ('.h','.cxx','.cc','.cpp','.icc'):
            sites=source_reads(path.read_text(errors='replace'),str(path.relative_to(genie)))
            if sites:
                reads.extend(sites)
                source_hashes[str(path)]=sha(path)
    with gzip.open(out/'catalogue.json.gz','wt') as stream:
        json.dump(catalogue,stream,allow_nan=False)
    write(out/'source-read-candidates.json',reads)
    write(out/'source-read-identity.json',source_hashes)
    with (out/'parameters.csv').open('w') as stream:
        fields=['id','key','type','value','category','winning_registry','configured_reachable','origin_status']
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(catalogue['parameters'])
    with (out/'xml-declarations.csv').open('w') as stream:
        fields=['source','line','param_set','name','type','text','kind','location']
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(catalogue['declarations'])
    summary={k:v for k,v in catalogue.items() if k not in ('parameters','declarations','configured_edges')}
    summary['resolved_xml']={k:dict(path=v,sha256=sha(v)) for k,v in raw['resolved_xml'].items() if v and Path(v).is_file()}
    summary['loaded_images']={p:sha(p) for p in raw['loaded_images'] if Path(p).is_file()}
    summary['lexical_read_sites']=len(reads)
    summary['nonliteral_read_sites']=sum(r['literal_key'] is None for r in reads)
    matrix_files={}
    for d in catalogue['declarations']:
        if d.get('importfile')=='true' and d.get('type','').startswith('mat-'):
            path=genie/d['text']
            matrix_files[str(path)]=dict(exists=path.is_file(),sha256=sha(path) if path.is_file() else None)
    summary['xml_matrix_assets']=matrix_files
    write(out/'summary.json',summary)
    print(json.dumps(catalogue['counts'],indent=2),flush=True)
    write(out/'manifest.json',{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':
    main()
