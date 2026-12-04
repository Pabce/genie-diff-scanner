#!/usr/bin/env python3
"""Native comparison at fitted parameters, preserving failures explicitly."""
import argparse,json,time,subprocess
from pathlib import Path
import numpy as np
from benchmark_xml_fit import digest,save
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fit',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--set',action='append',default=[]);ap.add_argument('--step',type=int,help='Check a saved accepted checkpoint');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 native_path=ROOT/'audit/nuclear-c12-2026-10-29/nuclear/identity.json';native=json.loads(native_path.read_text());binary=ROOT/'out/reference/nuclear_inelastic'
 for path,sha in native['native'].items():
  if digest(path)!=sha:raise ValueError('Native environment changed')
 if digest(binary)!=native['binary']:raise ValueError('Native binary changed')
 identity=json.loads((a.fit/'identity.json').read_text());di=identity['data'];source=a.fit/'summary.json'
 if a.step is None:summary=json.loads(source.read_text())
 else:
  source=a.fit/'history.json';rows=json.loads(source.read_text());row=next(r for r in rows if r['step']==a.step)
  summary=dict(parameters={c['name']:v for c,v in zip(identity['spec']['free'],row['theta'])})
 for item in a.set:
  key,value=item.split('=',1)
  if key not in summary['parameters']:raise ValueError('Override must belong to the prepared fit selection')
  summary['parameters'][key]=float(value)
 if digest(di['path'])!=di['sha256']:raise ValueError('Data changed')
 data=np.genfromtxt(di['path'],delimiter=',',names=True);indices=[100,180,249]
 inp=a.out/'points.txt';dest=a.out/'native.jsonl';receipt=a.out/'receipt.json'
 inp.write_text(''.join(' '.join(format(float(x),'.17g') for x in [data[i]['E_GeV'],data[i]['E_GeV']-data[i]['omega_GeV'],np.cos(np.deg2rad(data[i]['theta_deg'])),131072,192,1024])+'\n' for i in indices))
 command=[str(binary),'fold-cached',str(inp),str(dest)]+[f'{k}={v:.17g}' for k,v in summary['parameters'].items() if k not in ('QEL-EM-XSecScale','MEC-EM-XSecScale','RFG-NucRemovalE@Pdg=1000060120')]
 request=dict(command=command,fit_source_sha256=digest(source),step=a.step,native_identity_sha256=digest(native_path),indices=indices,
              input_sha256=digest(inp),driver_sha256=digest(__file__))
 if receipt.exists():
  rec=json.loads(receipt.read_text());assert rec['request']==request;print('Existing native endpoint result',rec['returncode']);return
 if dest.exists():dest.rename(dest.with_suffix(f'.partial-{time.time_ns()}'))
 start=time.monotonic()
 with (a.out/'native.log').open('w') as log:
  proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
  while True:
   try:status=proc.wait(timeout=15);break
   except subprocess.TimeoutExpired:print('Native endpoint running',round(time.monotonic()-start),'s',flush=True)
 rec=dict(request=request,returncode=status,seconds=time.monotonic()-start,output_sha256=digest(dest) if dest.exists() else None);save(receipt,rec)
 if status:print('Native endpoint failed; output/log retained',status,flush=True);return
 rows=[json.loads(x) for x in dest.read_text().splitlines()][1:];ref=np.array([[r['res'],r['dis']] for r in rows])
 if not a.set and a.step is None:
  with np.load(a.fit/'predictions.npz') as d:actual=d['final'][indices,2:]*(2*np.pi)
 else:
  from genie_diff_scanner.observables import cut_density_c12 as cd,c12
  from genie_diff_scanner.parameters import g21
  p=c12.Parameters()
  for key,value in summary['parameters'].items():p=c12.replace(p,g21.resolve(key).canonical,value)
  from check_cut_fit import load
  import jax
  prep=Path(identity['preparation_path']);_,_,plans,prep_identity=load(prep)
  if digest(prep/'identity.json')!=identity['preparation_identity']:raise ValueError('Preparation identity changed')
  positions=np.array([prep_identity['indices'].index(i) for i in indices])
  plan=jax.tree.map(lambda x:x[positions],plans[1]);actual=np.asarray(cd.values(plan,p))
 rel=abs(actual-ref)/np.maximum(abs(ref),1.)
 report=dict(jax=actual.tolist(),native=ref.tolist(),relative_error=rel.tolist(),passed=bool(np.isfinite(ref).all() and np.all(rel<.005)));save(a.out/'comparison.json',report);print(report,flush=True)

if __name__=='__main__':main()
