"""Development helper: immutable direct-native batches, receipts and safe resume.

Each configuration executes in its own process. Callers supply the exact native
source closure and interpreted JSON-lines protocol; no production code imports
this module. Heavy-compute locking belongs to the campaign's outer runner.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from genie_diff_scanner.inventory.native import atomic_json, validate_native_environment, verify_nominal_xml_precedence


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def configuration_snapshot(genie,tune):
    """Lock membership/content of the active native XML search namespaces.

    Master/global configuration files affect algorithm lookup before concrete
    registry export. New higher-precedence files must invalidate cached results.
    Default parameter-set 00 intentionally has no nested tune directory.
    """
    cmc,parameter_set,_=tune.rsplit('_',2)
    roots=([Path(genie)/'config'/cmc/tune] if parameter_set!='00' else [])
    roots += [Path(genie)/'config'/cmc,Path(genie)/'config']
    return {'roots':[str(p.resolve()) for p in roots],
            'files':{str(p.resolve()):sha(p) for root in roots for p in sorted(root.glob('*.xml')) if p.is_file()}}


class DirectCampaign:
    def __init__(self, output, binary, sources, *, genie, tune='G21_11a_00_000', timeout=120,
                 native_profile='fresh_process_direct_calls_no_skip_bits'):
        self.output, self.binary, self.genie = Path(output).resolve(), Path(binary).resolve(), Path(genie).resolve()
        self.tune, self.timeout = tune, timeout
        if not isinstance(native_profile, str) or not native_profile.strip():
            raise ValueError('An explicit nonempty native profile identity is required')
        validate_native_environment(self.genie)
        if os.environ.get('GENIE_PDG_TABLE'):
            raise ValueError('An explicit PDG override requires a separate reviewed profile')
        self.cache = self.output/'cache'; self.cache.mkdir(parents=True, exist_ok=True)
        paths = [self.binary, *map(Path, sources)]
        paths += sorted((self.genie/'lib').glob('*.dylib'))
        paths += sorted((self.genie/'data/evgen/catalogues/pdg').glob('*'))
        self.identity = dict(genie=str(self.genie),
            genie_commit=subprocess.check_output(['git','-C',str(self.genie),'rev-parse','HEAD'],text=True).strip(),
            files={str(p.resolve()):sha(p) for p in paths if p.is_file()},
            environment={k:os.environ.get(k) for k in ('GENIE','ROOTSYS','DYLD_LIBRARY_PATH','GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')},
            tune=tune, configuration_namespace=configuration_snapshot(self.genie,tune),
            native_profile=native_profile)
        if self.identity['genie_commit'] != 'b230cbdd6b35bedcd0725cd0962a9ff57d58d695':
            raise ValueError('Pinned native source commit changed')
        ip = self.output/'identity.json'
        if ip.exists() and json.loads(ip.read_text()) != self.identity:
            raise ValueError('Native identity changed: preserve this campaign and use a new output directory')
        atomic_json(ip,self.identity); self.identity_hash=digest(self.identity)
        self.calls=0; self.cached=0; self.native_seconds=0.

    def __call__(self, model, rows, overrides=None):
        if configuration_snapshot(self.genie,self.tune)!=self.identity['configuration_namespace']:
            raise ValueError('Native configuration namespace changed during campaign')
        request=dict(identity=self.identity_hash,model=model,rows=[list(r) for r in rows],overrides=overrides or {})
        key=digest(request);receipt=self.cache/(key+'.json');archive=self.cache/(key+'.json.gz')
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            if saved['request']!=request or sha(archive)!=saved['output_sha256']:
                raise ValueError('Native checkpoint request/output mismatch')
            for p,h in saved['loaded_image_hashes'].items():
                if sha(p)!=h:raise ValueError('Loaded native image changed: '+p)
            parsed=json.loads(gzip.decompress(archive.read_bytes()))
            verify_nominal_xml_precedence(self.genie,self.tune,parsed[0]['resolved_xml'])
            self.cached+=1
            print(f'Native resume: {model}, {len(rows)} rows, {key[:12]}',flush=True)
            return parsed
        attempt=self.cache/(key+f'-attempt-{len(list(self.cache.glob(key+"-attempt-*")))+1:03d}')
        attempt.mkdir();inp,raw,log=(attempt/n for n in ('input.txt','native.jsonl','stdout.log'))
        inp.write_text(''.join(' '.join(map(str,row))+'\n' for row in rows))
        command=[str(self.binary),model,str(inp),str(raw)]+[f'{k}={v}' for k,v in sorted((overrides or {}).items())]
        print(f'Native config {self.calls+1}: {model}, {len(rows)} rows, {overrides or {}}',flush=True)
        started=time.monotonic()
        with log.open('w') as stream:
            child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
            while True:
                try:code=child.wait(timeout=15);break
                except subprocess.TimeoutExpired:
                    elapsed=time.monotonic()-started
                    print(f'Native still active {elapsed:.0f}s; {log}',flush=True)
                    if elapsed>self.timeout:
                        child.kill();child.wait();raise TimeoutError(f'Native timeout, preserved {attempt}')
        if code:raise RuntimeError(f'Native exit {code}, preserved {attempt}')
        parsed=[json.loads(line) for line in raw.read_text().splitlines()]
        if len(parsed)!=len(rows)+1:raise ValueError('Incomplete native output')
        verify_nominal_xml_precedence(self.genie,self.tune,parsed[0]['resolved_xml'])
        for p in parsed[0]['resolved_xml'].values():
            resolved=str(Path(p).resolve())
            if (resolved not in self.identity['files']
                    and resolved not in self.identity['configuration_namespace']['files']):
                raise ValueError('Resolved XML absent from declared identity: '+p)
        payload=gzip.compress(json.dumps(parsed,separators=(',',':'),allow_nan=False).encode(),mtime=0)
        temp=archive.with_suffix('.tmp');temp.write_bytes(payload);temp.replace(archive)
        elapsed=time.monotonic()-started
        atomic_json(receipt,dict(request=request,output_sha256=sha(archive),command=command,seconds=elapsed,
            loaded_image_hashes={p:sha(p) for p in parsed[0]['loaded_images'] if Path(p).is_file()},
            attempt=str(attempt.relative_to(self.output))))
        self.calls+=1;self.native_seconds+=elapsed
        return parsed
