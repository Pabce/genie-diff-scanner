#!/usr/bin/env python3
"""Native two-step energy FD for live RS integration geometry at three interiors."""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from direct_native_campaign import sha
from validate_coherent_rs import campaign,inputs
from qualify_coherent_rs import compact_completed
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import coherent_rs as m
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 pilot=json.loads((args.pilot/'summary.json').read_text());assert pilot['passed'];fixture=json.loads((args.pilot/'fixture.json').read_text());p,table,c=inputs(fixture['header'])
 files=[Path(__file__),ROOT/'src/genie_diff_scanner/models/coherent_rs.py',ROOT/'scripts/validate_coherent_rs.py',ROOT/'reference/coherent_rs.cxx',args.pilot/'summary.json'];sources={str(f.resolve()):sha(f) for f in files}
 ip=out/'source-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==sources
 atomic_json(ip,sources);(out/'validator-source.py').write_bytes(Path(__file__).read_bytes())
 checks=[];start=time.monotonic()
 with Slot():native=campaign(out)
 for i,case in enumerate(pilot['totals']):
  with Slot():
   opts=case['options'];base=case['row'];energy=base[3];nodeopts={k:v for k,v in opts.items() if k!='mass_number'}
   fn=jax.jit(jax.value_and_grad(lambda e:m.integral(p,e,table=table,constants=c,y_order=12,x_order=16,**opts).value));value,ad=map(float,fn(energy))
   rows=[];segments=[]
   for fraction in (2e-5,5e-6):
    step=energy*fraction
    for sign in (-1,1):
     e=energy+sign*step;nd=m.nodes(e,table=table,constants=c,y_order=12,x_order=16,**nodeopts);x,y,w=map(np.asarray,nd[:3]);keep=w!=0;x,y,w=x[keep],y[keep],w[keep]
     begin=len(rows);rows.extend(base[:3]+[e,float(xx),float(yy),0] for xx,yy in zip(x,y));segments.append((begin,len(rows),w,e))
   raw=native('ReinSehgal',rows);values=np.asarray([r['value'] for r in raw[1:]])
   projected=[]
   for a,b,w,e in segments:
    result=float(np.dot(values[a:b],w));np.testing.assert_allclose(result,float(fn(e)[0]),rtol=2e-11,atol=1e-27);projected.append(result)
   records=[]
   for j,fraction in enumerate((2e-5,5e-6)):
    step=energy*fraction;fd=(projected[2*j+1]-projected[2*j])/(2*step);error=abs(fd-ad)*energy/abs(value)
    record=dict(step=step,ad=ad,native_fd=fd,scaled_error=error);records.append(record);assert error<3e-6,record
   checks.append(dict(case=base,value=value,checks=records,native_rows=len(rows)));atomic_json(out/'progress.json',checks);compact_completed(native)
   assert sources=={str(f.resolve()):sha(f) for f in files}
   print('RS live-energy boundary check passed',base[:4],max(r['scaled_error'] for r in records),flush=True)
 atomic_json(out/'summary.json',dict(passed=True,checks=checks,sources=sources,seconds=time.monotonic()-start,new_native=native.calls,reused_native=native.cached,scope='Three interior lab energies with live y/table/PCAC/x boundaries; table-endpoint coincidence derivatives remain explicitly undefined'))
if __name__=='__main__':main()
