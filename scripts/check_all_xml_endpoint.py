#!/usr/bin/env python3
"""Three-point scanner check with every fitted RES/DIS/nuclear XML override."""
import argparse,json,subprocess,time
from pathlib import Path
import numpy as np
from benchmark_xml_fit import digest,save
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fit',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    identity=json.loads((a.fit/'identity.json').read_text());summary=json.loads((a.fit/'summary.json').read_text())
    native_path=ROOT/'audit/nuclear-c12-2026-10-29/nuclear/identity.json';native=json.loads(native_path.read_text());binary=ROOT/'out/reference/nuclear_all_xml'
    for path,sha in native['native'].items():
        if digest(path)!=sha:raise ValueError('Native runtime changed: '+path)
    with np.load(a.fit/'predictions.npz') as f:data=f['data'];prediction=f['final']
    if digest(identity['data']['path'])!=identity['data']['sha256']:raise ValueError('Data changed')
    run_identity=dict(native_runtime=digest(native_path),binary=digest(binary),adapter=digest(ROOT/'reference/nuclear_inelastic.cxx'),scanner_commit=native['scanner_commit'],genie_commit=native['genie_commit'],tune=native['tune'],q2_min=native['q2_min'],units=native['units'],fit=digest(a.fit/'summary.json'),predictions=digest(a.fit/'predictions.npz'),driver=digest(__file__))
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=run_identity:raise ValueError('Validation identity changed')
    save(ip,run_identity);rows=[]
    for i in (100,180,249):
        inp=a.out/f'point-{i}.txt';dest=a.out/f'point-{i}.jsonl';receipt=a.out/f'point-{i}.receipt.json';row=data[i]
        inp.write_text(' '.join(format(float(x),'.17g') for x in [row['E_GeV'],row['E_GeV']-row['omega_GeV'],np.cos(np.deg2rad(row['theta_deg'])),131072,192,1024])+'\n')
        command=[str(binary),'fold-cached',str(inp),str(dest)]+[f'{k}={v:.17g}' for k,v in summary['parameters'].items() if k not in ('QEL-EM-XSecScale','MEC-EM-XSecScale','RFG-NucRemovalE@Pdg=1000060120')]
        if receipt.exists():
            rec=json.loads(receipt.read_text())
            if rec['command']!=command or digest(dest)!=rec['output_sha256']:raise ValueError('Changed native checkpoint')
        else:
            if dest.exists():dest.rename(dest.with_suffix(f'.partial-{time.time_ns()}'))
            start=time.monotonic()
            with (a.out/f'point-{i}.log').open('w') as log:
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                while True:
                    try:code=process.wait(timeout=15);break
                    except subprocess.TimeoutExpired:print('Native point',i,round(time.monotonic()-start),'seconds',flush=True)
            rec=dict(command=command,returncode=code,seconds=time.monotonic()-start,output_sha256=digest(dest) if dest.exists() else None,input_sha256=digest(inp));save(receipt,rec)
        if rec['returncode']:raise RuntimeError('Native failure retained in checkpoint')
        result=[json.loads(x) for x in dest.read_text().splitlines()]
        if len(result)!=2:raise RuntimeError('Incomplete native result')
        if not np.isclose(result[0]['r0'],summary['parameters']['NUCL-R0'],rtol=0,atol=1e-14):raise ValueError('R0 override did not reach runtime')
        reference=np.array([result[1]['res'],result[1]['dis']]);actual=prediction[i,2:]*(2*np.pi);rel=abs(actual-reference)/np.maximum(abs(reference),1.)
        rows.append(dict(index=i,jax=actual.tolist(),native=reference.tolist(),relative_error=rel.tolist(),passed=bool(np.isfinite(reference).all() and np.all(rel<.005))))
        save(a.out/'comparison.json',rows);print(rows[-1],flush=True)
    if not all(r['passed'] for r in rows):raise RuntimeError('Native endpoint comparison failed')
if __name__=='__main__':main()
