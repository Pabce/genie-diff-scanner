#!/usr/bin/env python3
"""Replay sealed direct-xy XML evidence through the independently checked map.

No new native calls: the outgoing map/Jacobian has no represented XML dependence.
Every reused native request and payload is hash verified; impossible outgoing
coordinates are excluded explicitly and reported, never given zero gradients.
"""
import argparse,fcntl,gzip,json,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
from direct_native_campaign import sha,digest
from validate_dis_general import ROOT,GENIE,parameters,options
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Target,Current
from genie_diff_scanner.models import dis_projection as p
from genie_diff_scanner.inventory.native import atomic_json


def main(lock):
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    previous=ROOT/'audit/full-port-execution-2026-10-31/dis-general/xsec-xml-v3'
    old=json.loads((previous/'summary.json').read_text());assert old['passed']
    identity=json.loads((previous/'identity.json').read_text());ih=digest(identity);assert ih==old['native_identity']
    for source,h in old['sources'].items():assert sha(ROOT/source)==h,source
    for source,h in identity['files'].items():assert sha(source)==h,source
    production=[Path(__file__),ROOT/'src/genie_diff_scanner/models/dis_projection.py'];ps={str(f.relative_to(ROOT)):sha(f) for f in production}
    records=[]
    def native(model,rows,changes):
        request=dict(identity=ih,model=model,rows=rows,overrides=changes);key=digest(request);receipt=previous/'cache'/(key+'.json');payload=previous/'cache'/(key+'.json.gz')
        r=json.loads(receipt.read_text());assert r['request']==request and sha(payload)==r['output_sha256']
        records.append(dict(receipt=str(receipt.relative_to(ROOT)),sha256=sha(receipt),payload_sha256=r['output_sha256']))
        return json.loads(gzip.decompress(payload.read_bytes()))
    grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'));summaries=[]
    for label in ('CHARM-GRV','CHARM-BYPDF','QPM-BY'):
        saved=json.loads((previous/(label+'-summary.json')).read_text());model=saved['model'];rows=saved['rows'];changes=saved['overrides'];raw=native(model,rows,changes);par=parameters(raw[0],model)
        assert par==saved['parameters'];groups={};selected=[];jacobians=[]
        for i,(r,n) in enumerate(zip(rows,raw[1:])):
            target,hit,probe,ci,e,x,y,quark,sea,assume,nonuc,mass=r;ml=n['lepton_mass'];mi=ml if ci==0 else 0.
            ep,c=p.from_xy(e,x,y,mass=mass,lepton_mass=ml,incident_mass=mi)
            if not (np.isfinite(ep) and np.isfinite(c) and abs(c)<1 and ep>ml and ep<e):continue
            key=(target,hit,probe,ci,quark,sea,assume,nonuc,mass,ml,mi,n['em_q2_min'])
            j=float(p.to_xy(e,ep,c,mass=mass,lepton_mass=ml,incident_mass=mi)[2])
            groups.setdefault(key,[]).append((len(selected),e,float(ep),float(c)));selected.append(i);jacobians.append(j)
        selected=np.array(selected);jacobians=np.array(jacobians);functions=[]
        for key,items in groups.items():
            target,hit,probe,ci,quark,sea,assume,nonuc,mass,ml,mi,cut=key
            opts=dict(target=Target(target,(target//10)%1000,(target//10000)%1000),hit_pdg=hit,probe_pdg=probe,current=(Current.EM,Current.CC,Current.NC)[ci],mass=mass,lepton_mass=ml,
                hit_quark=(quark,bool(sea)) if quark else None,assume_free_nucleon=bool(assume),**options(raw[0],model))
            opts['phase_space']=opts['phase_space']._replace(em_q2_min=cut)
            if model=='QPM':opts['no_nuclear_correction']=bool(nonuc)
            def build(opts,mi):return jax.jit(jax.vmap(lambda par,e,ep,c:p.density(grid,par,e,ep,c,family=model,incident_mass=mi,**opts),in_axes=(None,0,0,0)))
            arr=np.array(items);functions.append((arr[:,0].astype(int),jnp.array(arr[:,1:]),build(opts,mi)))
        def fn(par):
            answer=jnp.zeros(len(selected),dtype=jnp.float64)
            for indices,coords,kernel in functions:answer=answer.at[indices].set(kernel(par,*coords.T))
            return answer
        vector,unravel=ravel_pytree(par);flat=lambda v:fn(unravel(v));value=np.asarray(flat(vector));expected=np.array([r['value'] for r in raw[1:]])[selected]*jacobians
        np.testing.assert_allclose(value,expected,rtol=5e-10,atol=1e-28)
        print('Replay outgoing XML Jacobian '+label,flush=True);jac=np.asarray(jax.jacfwd(flat)(vector));assert np.isfinite(jac).all()
        keys=[(c,k) for c in sorted(par) for k in sorted(par[c])];checks=[]
        for col,(consumer,key) in enumerate(keys):
            prefix={'xsec':'top','structure':'sf','pdf':'pdf','charm':'charm'}[consumer];origin=par[consumer][key]
            for fraction in (5e-5,1.25e-5):
                step=fraction*max(abs(origin),.1);pair=[]
                for sign in (-1,1):
                    override={**changes,prefix+':'+key:origin+sign*step};perturbed=native(model,rows,override)
                    resolved=parameters(perturbed[0],model);reference=np.array([r['value'] for r in perturbed[1:]])[selected]*jacobians
                    np.testing.assert_allclose(np.asarray(fn(resolved)),reference,rtol=5e-10,atol=1e-28);pair.append(reference)
                fd=(pair[1]-pair[0])/(2*step);scale=np.maximum(abs(expected),1e-20*jacobians)
                error=float(np.max(abs(fd-jac[:,col])*max(abs(origin),.1)/scale));assert error<3e-5,(label,consumer,key,error)
                checks.append(dict(consumer=consumer,key=key,step=step,max_scaled_error=error))
            atomic_json(out/(label+'-progress.json'),checks)
        tangent=jnp.linspace(.01,.02,len(vector));cot=jnp.linspace(.1,1.,len(selected))
        _,jvp=jax.jvp(flat,(vector,),(tangent,));_,pull=jax.vjp(flat,vector)
        np.testing.assert_allclose(jnp.vdot(jvp,cot),jnp.vdot(tangent,pull(cot)[0]),rtol=5e-12,atol=1e-26)
        record=dict(passed=True,label=label,selected_indices=selected.tolist(),excluded_indices=sorted(set(range(len(rows)))-set(selected)),coordinates=keys,
            value=value.tolist(),native_projected=expected.tolist(),jacobian=jac.tolist(),geometry_jacobian=jacobians.tolist(),checks=checks)
        atomic_json(out/(label+'-summary.json'),record);summaries.append(dict(label=label,points=len(selected),coordinates=len(keys),max_scaled_error=max(c['max_scaled_error'] for c in checks)))
        print('Outgoing XML replay passed '+str(summaries[-1]),flush=True)
        atomic_json(out/'receipts.json',records);fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2.);fcntl.flock(lock,fcntl.LOCK_EX)
    assert ps=={str(f.relative_to(ROOT)):sha(f) for f in production}
    atomic_json(out/'summary.json',dict(passed=True,profiles=summaries,source=ps,native_new=0,reused_receipts=len(records),old_summary_sha256=sha(previous/'summary.json'),
        scope='XML-independent outgoing-coordinate composition on explicitly selected physical points; no new native FD, no finite-bin or nuclear-boost claim'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('DIS outgoing XML replay waiting/running; immutable native receipts retained',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('DIS outgoing XML replay waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main(lock)
    finally:stop.set()
