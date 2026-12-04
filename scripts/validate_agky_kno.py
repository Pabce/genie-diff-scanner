#!/usr/bin/env python3
"""Direct native AGKY histogram values and cap-invariant XML coordinates."""
import argparse,fcntl,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core import Current
from genie_diff_scanner.models import agky_kno as agky
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def main(lock):
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--xml',action='store_true');args=ap.parse_args();out=args.output.resolve()
    sources=[ROOT/'reference/agky_kno.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/agky_kno-build-command.json',ROOT/'scripts/direct_native_campaign.py']
    sources += [GENIE/'src'/n for n in ('Physics/Hadronization/AGKYLowW2019.cxx','Physics/Hadronization/AGKYLowW2019.h','Framework/Utils/KineUtils.cxx','Framework/Conventions/Constants.h')]
    native=DirectCampaign(out,ROOT/'out/reference/agky_kno',sources,genie=GENIE,native_profile='AGKY_private_MultiplicityProb_via_member_pointer; ordinary_factory; no_event_generation; cap_invariant_domain_only')
    processing={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'src/genie_diff_scanner/models/agky_kno.py')}
    rows=[]
    for current,probes in ((0,(11,-11,13,-13,15,-15)),(1,(12,-12,14,-14,16,-16)),(2,(12,-12,14,-14,16,-16))):
        for hit in (2212,2112):
            for probe in probes:
                for w in (1.05,1.1,1.25,1.55,1.85,2.15,2.30):rows.append([hit,probe,current,w,0,1,0])
                for low,renorm,charm in ((0,0,0),(0,1,0),(1,1,0),(1,0,1)):
                    rows.append([hit,probe,current,1.65,charm,low,renorm])
    raw=native('AGKY',rows);p={key:float(raw[0]['registry'][key]['value']) for key in agky.KEYS}
    groups={}
    for i,row in enumerate(rows):
        hit,probe,current,w,charm,low,renorm=row
        canonical_probe=(11 if current==0 else 12)*(1 if probe>0 else -1)
        key=(hit,canonical_probe,current,charm,low,renorm);groups.setdefault(key,[]).append((i,w))
    compiled=[]
    for key,items in groups.items():
        hit,probe,current,charm,low,renorm=key
        def build(hit,probe,current,charm,low,renorm):
            return jax.jit(jax.vmap(lambda par,w:agky.multiplicity_histogram(par,w,hit_pdg=hit,probe_pdg=probe,
                current=(Current.EM,Current.CC,Current.NC)[current],charm_event=bool(charm),low_mult_suppression=bool(low),renormalize=bool(renorm)).values,in_axes=(None,0)))
        compiled.append((np.array([i for i,w in items]),jnp.array([w for i,w in items]),build(*key)))
    def fn(par):
        result=jnp.zeros((len(rows),17))
        for indices,w,f in compiled:result=result.at[indices].set(f(par,w))
        return result
    expected=np.asarray([r['values'] for r in raw[1:]],dtype=float);actual=np.asarray(fn(p))
    assert np.isfinite(expected).all();np.testing.assert_allclose(actual,expected,rtol=3e-12,atol=3e-15)
    print(f'AGKY cap-invariant native baseline passed {len(rows)} histograms',flush=True)
    checks=[]
    if args.xml:
        jac=jax.jacfwd(fn)(p)
        assert all(np.isfinite(np.asarray(a)).all() for a in jac.values())
        for key in agky.KEYS:
            fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2.)
            print('AGKY XML waiting for shared slot: '+key,flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
            assert processing=={k:sha(ROOT/k) for k in processing}
            for fraction in (2e-4,5e-5):
                step=fraction*max(abs(p[key]),.1);pair=[]
                for sign in (-1,1):
                    override={key:p[key]+sign*step};rr=native('AGKY',rows,override)
                    par={k:float(rr[0]['registry'][k]['value']) for k in agky.KEYS}
                    assert par==dict(p,**override)
                    values=np.asarray([r['values'] for r in rr[1:]],dtype=float)
                    np.testing.assert_allclose(fn(par),values,rtol=3e-12,atol=3e-15);pair.append(values)
                fd=(pair[1]-pair[0])/(2*step)
                error=float(np.max(abs(fd-np.asarray(jac[key]))*max(abs(p[key]),.1)/np.maximum(np.max(abs(expected),axis=1,keepdims=True),1e-10)))
                record=dict(key=key,step=step,scaled_error=error);checks.append(record);atomic_json(out/'progress.json',checks)
                assert error<3e-5,record
            print('AGKY native XML passed '+key,flush=True)
    assert processing=={k:sha(ROOT/k) for k in processing}
    atomic_json(out/'summary.json',dict(passed=True,rows=rows,parameters=p,native=expected.tolist(),checks=checks,
        sources=processing,native_identity=native.identity_hash,scope='Direct cap-invariant multiplicity histograms only; Wcut moving integrals, top joins and cached branches remain separate'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(15):print('AGKY histogram campaign waiting/running; completed native configurations saved',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('AGKY histogram campaign waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main(lock)
    finally:stop.set()
