#!/usr/bin/env python3
"""Independent native weak RES validation; initial helicity dependency profile."""
import argparse,fcntl,json,os,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import res_weak_helicity as h
from direct_native_campaign import DirectCampaign,sha
ROOT=Path(__file__).resolve().parents[1];GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();sources=[ROOT/'reference/res_weak.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/res-weak-build-command.json']
    build=json.loads((ROOT/'out/reference/res-weak-build-receipt.json').read_text());assert build['source_sha256']==sha(ROOT/'reference/res_weak.cxx') and build['binary_sha256']==sha(ROOT/'out/reference/res_weak')
    for name in ('RSHelicityAmplModelCC','RSHelicityAmplModelNCp','RSHelicityAmplModelNCn','RSHelicityAmpl','FKR'):
        sources.extend((GENIE/'src/Physics/Resonance/XSection').glob(name+'.*'))
    for name in ('CommonParam','RSHelicityAmplModelCC','RSHelicityAmplModelNCp','RSHelicityAmplModelNCn','master_config','ModelConfiguration'):
        sources.extend([GENIE/'config'/(name+'.xml'),GENIE/'config/G21_11a'/(name+'.xml')])
    sources.extend(GENIE/'src'/p for p in ('Framework/Conventions/Constants.h','Framework/ParticleData/BaryonResUtils.cxx','Framework/Algorithm/Algorithm.cxx','Framework/Algorithm/AlgConfigPool.cxx','Framework/Utils/XmlParserUtils.cxx','Framework/Utils/TuneId.cxx'))
    native=DirectCampaign(out,ROOT/'out/reference/res_weak',sources,genie=GENIE)
    rng=np.random.default_rng(20261031);points=[(lam,np.eye(9)[i]) for lam in (0.,.3,1.7) for i in range(9)]+[(rng.uniform(.01,3),rng.normal(size=9)) for _ in range(8)]
    rows=[[current,res,lam,*f] for current in range(3) for lam,f in points for res in range(18)]
    base=native('helicity',rows);theta=base[0]['registries'][1]['WeinbergAngle']['value'];reference=np.asarray([r['value'] for r in base[1:]])
    def predict(angle,selected_rows=rows):
        values=[]
        for current,name in enumerate(('CC','NCp','NCn')):
            rr=[r for r in selected_rows if r[0]==current]
            if not rr:continue
            lam=jnp.array([r[2] for r in rr]);fields=jnp.array([r[3:] for r in rr]);res=jnp.array([r[1] for r in rr])
            amplitudes=h.amplitudes(name,lam,jnp.broadcast_to(fields[:,None,:],(len(rr),18,9)),sin2theta=jnp.sin(angle)**2)
            values.append(amplitudes[jnp.arange(len(rr)),res])
        return jnp.concatenate(values)
    fn=jax.jit(predict);actual=np.asarray(fn(theta));np.testing.assert_allclose(actual,reference,rtol=2e-12,atol=8e-14)
    ad=np.asarray(jax.jit(jax.jacfwd(fn))(theta));checks=[]
    for fraction in (2e-5,5e-6):
        step=fraction*theta;values=[]
        for sign in (-1,1):
            data=native('helicity',rows,{'WeinbergAngle':theta+sign*step});v=np.asarray([r['value'] for r in data[1:]])
            np.testing.assert_allclose(fn(theta+sign*step),v,rtol=2e-12,atol=8e-14);values.append(v)
        error=float(np.max(abs((values[1]-values[0])/(2*step)-ad)/np.maximum(abs(reference),1.)))
        assert error<2e-7;checks.append(dict(key='WeinbergAngle',step=step,max_scaled_derivative_error=error))
        atomic_json(out/'progress.json',dict(state='running',completed=checks));print(f'Helicity Weinberg FD step {step:g} passed',flush=True)
    # Independent lambda finite differences at random nonzero fields. All
    # changed rows are ordinary native Compute inputs, not configuration edits.
    subset=[r for r in rows if r[2]>0 and sum(v!=0 for v in r[3:])>1][:]
    step=1e-5;minus=[r[:2]+[r[2]-step]+r[3:] for r in subset];plus=[r[:2]+[r[2]+step]+r[3:] for r in subset]
    changed=native('helicity',minus+plus);v=np.asarray([r['value'] for r in changed[1:]])
    fd=(v[len(subset):]-v[:len(subset)])/(2*step);actual_derivatives=[]
    for current,name in enumerate(('CC','NCp','NCn')):
        rr=[r for r in subset if r[0]==current];lam=jnp.array([r[2] for r in rr]);f=jnp.array([r[3:] for r in rr]);res=jnp.array([r[1] for r in rr])
        ff=jnp.broadcast_to(f[:,None,:],(len(rr),18,9))
        func=lambda lam:h.amplitudes(name,lam,ff,sin2theta=jnp.sin(theta)**2)[jnp.arange(len(rr)),res]
        _,tangent=jax.jvp(func,(lam,),(jnp.ones_like(lam),));actual_derivatives.append(np.asarray(tangent))
    actual_derivatives=np.concatenate(actual_derivatives);lamerr=float(np.max(abs(fd-actual_derivatives)/np.maximum(abs(fd),1.)));assert lamerr<2e-8
    atomic_json(out/'fixtures.json',dict(rows=rows,native=reference.tolist(),WeinbergAngle=theta))
    summary=dict(state='passed',profile='CC_NCp_NCn_helicity_dependency_only',native_rows=len(rows),amplitudes_per_row=6,coefficient_counts={k:len(v) for k,v in h.COEFFICIENTS.items()},
        max_scaled_value_error=float(np.max(abs(actual-reference)/np.maximum(abs(reference),1.))),xml_checks=checks,lambda_derivative_rows=len(subset),lambda_max_scaled_derivative_error=lamerr,
        source_identity={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'src/genie_diff_scanner/models/res_weak_helicity.py',ROOT/'scripts/derive_res_weak_helicity.py',Path(__file__))},native_identity_hash=native.identity_hash,
        timing=dict(seconds=time.monotonic()-started,fresh_native_calls=native.calls,reused_native_calls=native.cached),cross_section_qualification=False,full_P14_complete=False)
    atomic_json(out/'summary.json',summary);print('Weak helicity dependency qualification passed',flush=True)

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        print('Weak helicity validation waiting for shared lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
