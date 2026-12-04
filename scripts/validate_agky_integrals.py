#!/usr/bin/env python3
"""Native finite-W histogram projections with all live AGKY XML controls."""
import argparse,fcntl,json,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core import Current
from genie_diff_scanner.models import agky_kno as agky,agky_integrals as ai
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from archive_direct_raw import archive_completed
from validate_agky_kno import ROOT,GENIE


def main(lock):
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve()
    sources=[ROOT/'reference/agky_kno.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/agky_kno-build-command.json',ROOT/'scripts/direct_native_campaign.py']
    sources += [GENIE/'src'/n for n in ('Physics/Hadronization/AGKYLowW2019.cxx','Physics/Hadronization/AGKYLowW2019.h','Framework/Utils/KineUtils.cxx','Framework/Conventions/Constants.h')]
    native=DirectCampaign(out,ROOT/'out/reference/agky_kno',sources,genie=GENIE,native_profile='AGKY_private_MultiplicityProb_via_member_pointer; ordinary_factory; no_event_generation; cap_invariant_domain_only')
    processing={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'scripts/archive_direct_raw.py',ROOT/'src/genie_diff_scanner/models/agky_kno.py',ROOT/'src/genie_diff_scanner/models/agky_integrals.py')}
    raw=native('AGKY',[[2212,12,1,1.6,0,1,0]]);p={k:float(raw[0]['registry'][k]['value']) for k in agky.KEYS}
    profiles=[(hit,sign*(11 if c==0 else 12),c) for c in range(3) for hit in (2212,2112) for sign in (1,-1)]
    bounds=(1.1,2.25)
    identity=digest(dict(sources=processing,native=native.identity_hash,parameters=p,profiles=profiles,bounds=bounds))
    compiled={};gradients={}
    for order in (16,32):
        def build(order):
            def fn(par):
                return jnp.stack([ai.histogram_integral(par,bounds,order=order,hit_pdg=h,probe_pdg=probe,
                    current=(Current.EM,Current.CC,Current.NC)[c]) for h,probe,c in profiles])
            return jax.jit(fn),jax.jit(jax.jacfwd(fn))
        compiled[order],gradients[order]=build(order)
    def compute(par,overrides,order,tag,with_gradient=False):
        file=out/(tag+'.json');request=dict(identity=identity,parameters=par,overrides=overrides,order=order,with_gradient=with_gradient)
        if file.exists():
            result=json.loads(file.read_text());assert result['request']==request;return result
        print('AGKY W-integral vector '+tag,flush=True)
        value=np.asarray(compiled[order](par));grad=jax.tree_util.tree_map(lambda x:np.asarray(x).tolist(),gradients[order](par)) if with_gradient else None
        if grad:assert all(np.isfinite(v).all() for v in map(np.asarray,grad.values()))
        w,weights,valid=ai.nodes(par,bounds,order=order);assert valid
        w,weights=map(np.asarray,(w,weights));active=weights!=0;w=w[active];weights=weights[active]
        rows=[[h,probe,c,float(ww),0,1,0] for h,probe,c in profiles for ww in w]
        native_rows=native('AGKY',rows,overrides)
        assert {k:float(native_rows[0]['registry'][k]['value']) for k in agky.KEYS}==par
        values=np.asarray([r['values'] for r in native_rows[1:]],dtype=float).reshape(len(profiles),len(w),17)
        expected=np.einsum('pwn,w->pn',values,weights)
        assert np.isfinite(value).all();np.testing.assert_allclose(value,expected,rtol=4e-12,atol=3e-15)
        result=dict(request=request,value=value.tolist(),native=expected.tolist(),gradient=grad,native_rows=len(rows))
        atomic_json(file,result);archive_completed(out);return result
    coarse=compute(p,{},16,'nominal-16',True);fine=compute(p,{},32,'nominal-32',True)
    val=np.asarray(fine['value']);scale=np.maximum(np.max(abs(val),axis=1,keepdims=True),1e-10)
    dv=float(np.max(abs(np.asarray(coarse['value'])-val)/scale))
    dg=max(float(np.max(abs(np.asarray(coarse['gradient'][k])-np.asarray(fine['gradient'][k]))*max(abs(p[k]),.1)/scale)) for k in p)
    atomic_json(out/'refinement.json',dict(value=dv,gradient=dg,value_gate=3e-9,gradient_gate=3e-8));assert dv<3e-9 and dg<3e-8
    checks=[]
    for key in agky.KEYS:
        fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2.);print('AGKY W-integrals waiting for slot: '+key,flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
        assert processing=={k:sha(ROOT/k) for k in processing}
        for fraction in (2e-4,5e-5):
            step=fraction*max(abs(p[key]),.1);pair=[]
            for sign in (-1,1):
                override={key:p[key]+sign*step};par=dict(p,**override)
                pair.append(np.asarray(compute(par,override,32,f'fd-{key}-{fraction}-{sign}')['native']))
            fd=(pair[1]-pair[0])/(2*step)
            error=float(np.max(abs(fd-np.asarray(fine['gradient'][key]))*max(abs(p[key]),.1)/scale))
            record=dict(key=key,step=step,scaled_error=error);checks.append(record);atomic_json(out/'progress.json',checks)
            assert np.isfinite(error) and error<3e-5,record
        print('AGKY W-integral XML passed '+key,flush=True)
    atomic_json(out/'summary.json',dict(passed=True,identity=identity,parameters=p,profiles=profiles,w_bounds=bounds,
        value=fine['value'],checks=checks,refinement_value=dv,refinement_gradient=dg,sources=processing,
        scope='Finite-W AGKY histogram projection, units GeV; no cross-section or cached joining qualification'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(15):print('AGKY W-integral campaign waiting/running; completed vectors saved',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('AGKY W-integrals waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main(lock)
    finally:stop.set()
