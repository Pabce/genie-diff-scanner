#!/usr/bin/env python3
"""Fresh pure density checks across retained native nominal2/3/4 rows."""
from pathlib import Path
import hashlib,math
import numpy as np
from susav2_mec_domain_common import ROOT,BASE,read,sha,slot,load_case
from susav2_mec_domain_source_bridge import verify
from susav2_mec_domain_archives import node_bytes
from genie_diff_scanner.inventory.native import atomic_json

def main():
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    from genie_diff_scanner.models import mec_general as point
    fixture=BASE/'pure-v3/inputs.json';f=read(fixture);profile,asset=load_case(f)
    p={k:v for k,v in f['parameters'].items() if k!='NSV-Q3Max'};e=f['energy'];mf=f['constants']['final_mass']
    def density(q):
        q0,q3=q;k=jnp.sqrt((e-q0)**2-mf*mf);t=e-q0-mf;c=(e*e+k*k-q3*q3)/(2*e*k)
        pred=point.differential(asset.tensor,profile,p,e,t,c,**f['constants'])
        return pred.total*q3/(e*k),pred.value_status[0]
    evaluate=jax.jit(jax.vmap(density));reports=[];files={str(fixture):sha(fixture),str(Path(__file__).resolve()):sha(Path(__file__).resolve()),str(ROOT/'scripts/susav2_mec_domain_archives.py'):sha(ROOT/'scripts/susav2_mec_domain_archives.py')}
    out=BASE/'saved-density-review-v1';out.mkdir(exist_ok=True)
    with slot('sampled saved nominal2/3/4 native density rows'):
        for order in (2,3,4):
            folder=BASE/('native-gauss3-v1' if order==3 else 'native-v1')/f'inclusive-nominal-{order}'
            for path in sorted(folder.glob('chunk-[0-9][0-9][0-9].json')):
                r=read(path);raw=node_bytes(r['nodes_path']);assert hashlib.sha256(raw).hexdigest()==r['nodes_sha256']
                rows=np.frombuffer(raw,dtype=np.float64).reshape((-1,4));idx=np.unique(np.linspace(0,len(rows)-1,min(2048,len(rows)),dtype=int));sample=rows[idx]
                actual,status=evaluate(jnp.asarray(sample[:,:2]));actual=np.asarray(actual);status=np.asarray(status);want=sample[:,3]
                assert np.isfinite(actual).all() and np.all(status<=1)
                scaled=np.abs(actual-want)/np.maximum(np.abs(want),1e-12);err=float(scaled.max());assert err<3e-10,(order,path,err)
                report=dict(passed=True,order=order,chunk=r['index'],sampled_rows=len(idx),observed_rows=len(rows),max_density_scaled_error=err,maximum_absolute_error=float(np.max(abs(actual-want))),chunk_receipt_sha256=sha(path));reports.append(report);files[str(path)]=sha(path)
                print('Saved nominal native density check',report,flush=True)
        verify(files);atomic_json(out/'result.json',dict(passed=True,native_density_calls=0,rows=sum(r['sampled_rows'] for r in reports),chunks=len(reports),point_gate=3e-10,density_scale_floor=1e-12,max_scaled_error=max(r['max_density_scaled_error'] for r in reports),checks=reports,files=files))
if __name__=='__main__':main()
