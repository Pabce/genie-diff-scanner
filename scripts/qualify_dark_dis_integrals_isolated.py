#!/usr/bin/env python3
"""Launch two source-locked isolated dark-DIS finite-integral operator proofs."""
import argparse,json,os,subprocess,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
from validate_dark_dis_integrals import profile,slot,ROOT

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();campaign=a.campaign.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (campaign/'summary.json').exists():assert json.loads((campaign/'summary.json').read_text())['state']=='native_XML_passed'
    else:
        # Operator transport is independently meaningful while native FD units
        # finish; final promotion still requires the separate complete seal.
        orders=json.loads((campaign/'processing-config.json').read_text())['orders']
        for mode in (0,2):
            low,high=[np.load(campaign/f'Velocity{mode}-order{order}.npz') for order in orders];den=max(abs(float(high['value'])),1e-25);scales=np.maximum(abs(high['vector']),.1)
            assert float(abs(low['value']-high['value'])/den)<2e-7 and float(np.max(abs(low['jacobian']-high['jacobian'])*scales/den))<3e-6
    sources=json.loads((campaign/'identity.json').read_text());assert all(sha(p)==h for p,h in sources.items())
    env={'HOME':str(Path.home()),'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','JAX_PLATFORMS':'cpu'};reports=[]
    config=json.loads((campaign/'processing-config.json').read_text());fine=config['orders'][1]
    for mode in (0,2):
        saved,options=profile(mode);options['target']=asdict(options['target']);options['constants']=options['constants']._asdict();label=f'Velocity{mode}';array=campaign/f'{label}-order{fine}.npz';receipt=json.loads(array.with_suffix('.json').read_text());assert sha(array)==receipt['sha256'];z=np.load(array)
        payload=dict(profile=label,names=receipt['names'],vector=z['vector'].tolist(),value=float(z['value']),jacobian=z['jacobian'].tolist(),scales=np.maximum(abs(z['vector']),.1).tolist(),energy=config['energy'],w_bounds=config['w_bounds'],q2_bounds=config['q2_bounds'],q_order=fine,x_order=fine,options=options,asset_path=saved['asset_path'],asset_sha256=saved['asset_sha256'],campaign_identity_sha256=sha(campaign/'identity.json'))
        inp=out/f'{label}-input.json'
        if inp.exists():assert json.loads(inp.read_text())==payload
        else:atomic_json(inp,payload)
        result=out/f'{label}-input-result.json';operator=out/f'{label}-input-operators.npz';rp=out/f'{label}-receipt.json';identity={str(p):sha(p) for p in (Path(__file__),ROOT/'scripts/check_dark_dis_integrals_isolated.py',inp,campaign/'identity.json',array)}
        if rp.exists():
            r=json.loads(rp.read_text());assert r['identity']==identity and sha(result)==r['result_sha256'] and sha(operator)==json.loads(result.read_text())['operators_sha256'];reports.append(r);continue
        command=[str(ROOT/'.venv/bin/python'),'-I',str(ROOT/'scripts/check_dark_dis_integrals_isolated.py'),str(inp)]
        with slot('Dark DIS finite isolated '+label):
            begin=time.monotonic()
            with (out/f'{label}.log').open('w') as stream:subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=600)
            r=json.loads(result.read_text());assert r['passed'];r=dict(identity=identity,command=command,environment=env,seconds=time.monotonic()-begin,result_sha256=sha(result));atomic_json(rp,r);reports.append(r)
        time.sleep(2)
    assert all(sha(p)==h for p,h in sources.items());atomic_json(out/'summary.json',dict(passed=True,cases=reports,scope='two finite E20 W/Q² bins;all28coordinates;eager/JIT/JVP/fullVJP;-I;audit-noGENIE/ROOT/files/processes;actualMachOimages'))

if __name__=='__main__':main()
