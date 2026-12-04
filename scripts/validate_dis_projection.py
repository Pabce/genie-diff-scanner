#!/usr/bin/env python3
"""Stationary-hit DIS outgoing-coordinate native bridge with saved comparisons."""
import argparse,fcntl,json,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha,digest
from validate_dis_general import ROOT,GENIE,source_files,parameters,options
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Target,Current
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import dis_projection as projection


def rows(model):
    branches=[(1000010010,2212,14,1),(1000000010,2112,-14,1),(1000060120,2212,16,1),
        (1000180400,2112,-16,1),(1000260560,2212,12,2),(1000010020,2112,-12,2)]
    if model=='QPM':branches += [(1000060120,2212,11,0),(1000260560,2112,-13,0),(1000822080,2212,15,0)]
    result=[]
    for target,hit,probe,ci in branches:
        for sign in (1,-1):
            for mass in (.86,.938272081 if hit==2212 else .939565413):
                for e in (20.,50.):result.append([target,hit,sign*probe,ci,e,.21,.53,0,0,0,0,mass,0,0])
    return result


def main(lock):
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=[p for p in source_files() if p.name not in ('dis_general.cxx','dis_general-build-command.json')]
    sources += [ROOT/'reference/dis_projection.cxx',ROOT/'out/reference/dis_projection-build-command.json',GENIE/'src/Framework/Utils/KineUtils.cxx']
    native=DirectCampaign(out,ROOT/'out/reference/dis_projection',sources,genie=GENIE,native_profile='stationary_hit_xy_to_WQ2_to_Tlctl_native_Jacobian_chain; exact_incident_mass')
    production=[ROOT/'src/genie_diff_scanner/models'/n for n in ('dis_projection.py','dis_general.py','charm_dis.py','dis_structure.py','inelastic_phase_space.py')]
    production += [Path(__file__)]
    identity={str(p.relative_to(ROOT)):sha(p) for p in production};ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity
    atomic_json(ip,identity)
    grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'));summaries=[]
    for model in ('QPM','CHARM'):
        rr=rows(model);raw=native(model,rr);p=parameters(raw[0],model);actual=[];geometry=[]
        grouped={}
        for i,(r,v) in enumerate(zip(rr,raw[1:])):
            key=tuple(r[:4])+(v['lepton_mass'],v['incident_mass'])
            grouped.setdefault(key,[]).append((i,r,v))
        values=np.zeros(len(rr))
        for key,cases in grouped.items():
            target,hit,probe,ci,ml,mi=key
            opts=dict(target=Target(target,(target//10)%1000,(target//10000)%1000),hit_pdg=hit,probe_pdg=probe,current=(Current.EM,Current.CC,Current.NC)[ci],lepton_mass=ml,**options(raw[0],model))
            fn=jax.jit(jax.vmap(lambda par,e,ep,c,mass:projection.density(grid,par,e,ep,c,family=model,incident_mass=mi,mass=mass,**opts),in_axes=(None,0,0,0,0)))
            a=np.array([[r[4],v['projected_energy'],v['projected_cosine'],r[11]] for _,r,v in cases]);vv=np.asarray(fn(p,*map(jnp.asarray,a.T)))
            for (i,r,v),value in zip(cases,vv):
                values[i]=value
                mapped=projection.to_xy(r[4],v['projected_energy'],v['projected_cosine'],mass=r[11],lepton_mass=ml,incident_mass=mi)
                np.testing.assert_allclose(np.asarray(mapped),[r[5],r[6],v['jacobian']],rtol=2e-12,atol=1e-13)
                np.testing.assert_allclose(v['q2_fourvector'],2*r[11]*r[4]*r[5]*r[6],rtol=2e-12,atol=1e-12)
                np.testing.assert_allclose(v['jacobian'],v['jacobian_fd'],rtol=2e-8,atol=0.)
                np.testing.assert_allclose(v['projected_value'],v['value']*v['jacobian'],rtol=1e-12,atol=1e-28)
                geometry.append(abs(v['jacobian']/v['jacobian_fd']-1))
        expected=np.array([r['projected_value'] for r in raw[1:]])
        np.testing.assert_allclose(values,expected,rtol=5e-10,atol=1e-28)
        record=dict(model=model,rows=rr,native_rows=raw[1:],parameters=p,standalone=values.tolist())
        atomic_json(out/(model+'-comparison.json'),record)
        summary=dict(model=model,points=len(rr),maximum_scaled_value_error=float(np.max(abs(values-expected)/np.maximum(abs(expected),1e-25))),maximum_jacobian_fd_error=max(geometry))
        summaries.append(summary);atomic_json(out/'progress.json',summaries);print('DIS projection passed '+json.dumps(summary),flush=True)
        fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2.);fcntl.flock(lock,fcntl.LOCK_EX)
    assert identity=={str(p.relative_to(ROOT)):sha(p) for p in production}
    atomic_json(out/'summary.json',dict(passed=True,profiles=summaries,identity=identity,native_identity=native.identity_hash,
        scope='Stationary-hit outgoing-lepton point measure; no nuclear boost, finite angular bin or KNO qualification'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('DIS projection bridge waiting/running; native batches and completed families checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('DIS projection bridge waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main(lock)
    finally:stop.set()
