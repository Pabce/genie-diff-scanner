#!/usr/bin/env python3
"""Checkpointed native scanner fold comparisons across moving Wcut."""
import argparse,json,time,subprocess,hashlib
from pathlib import Path
import numpy as np
from benchmark_xml_fit import digest,save

ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 base=ROOT/'audit/nuclear-c12-2026-10-29/nuclear/identity.json';native=json.loads(base.read_text());binary=ROOT/'out/reference/nuclear_inelastic'
 for path,sha in native['native'].items():
  if digest(path)!=sha:raise ValueError('Native environment changed: '+path)
 if digest(binary)!=native['binary']:raise ValueError('Native binary changed')
 source=ROOT/'out/fit-optimization-2026-10-30/trial-v5/identity.json';data_id=json.loads(source.read_text())['data'];data=np.genfromtxt(data_id['path'],delimiter=',',names=True)
 identity=dict(native_identity_sha256=digest(base),native_inputs_verified=True,binary_sha256=digest(binary),data=data_id,driver_sha256=digest(__file__))
 ip=a.out/'identity.json'
 if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Native check identity mismatch')
 save(ip,identity)
 for wc in [1.69,1.6,1.4]:
  tag=f'cut-{wc}';dest=a.out/(tag+'.jsonl');rec=a.out/(tag+'.receipt.json');inp=a.out/(tag+'.txt')
  indices=[100,180,249];rows=[]
  for i in indices:
   r=data[i];rows.append([r['E_GeV'],r['E_GeV']-r['omega_GeV'],np.cos(np.deg2rad(r['theta_deg'])),131072,192,1024])
  text=''.join(' '.join(format(x,'.17g') for x in row)+'\n' for row in rows);inp.write_text(text)
  cmd=[str(binary),'fold-cached',str(inp),str(dest),f'Wcut={wc}','NRB-EM-XSecScale=1.2']
  request=dict(indices=indices,input_sha256=digest(inp),command=cmd)
  if rec.exists():
   saved=json.loads(rec.read_text());assert saved['request']==request and digest(dest)==saved['output_sha256'];print('Reuse',tag,flush=True);continue
  if dest.exists():dest.rename(dest.with_suffix(f'.partial-{time.time_ns()}'))
  start=time.monotonic();print('Native start',tag,flush=True)
  with (a.out/(tag+'.log')).open('w') as log:
   proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
   while True:
    try:status=proc.wait(timeout=15);break
    except subprocess.TimeoutExpired:print(tag,'running',round(time.monotonic()-start),'s',flush=True)
  if status:raise RuntimeError('Native comparison failed; preserve partial artifacts')
  save(rec,dict(request=request,seconds=time.monotonic()-start,output_sha256=digest(dest)));print('Native saved',tag,flush=True)

if __name__=='__main__':main()
