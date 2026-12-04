#!/usr/bin/env python3
"""Bounded actual RES parent fresh-total pilot with refinement and diagnostics."""
import argparse,json,threading,time
from pathlib import Path
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from validate_res_linear import ROOT,GENIE,parameters,constants,check_overrides
from qualify_res_linear import manifest,unpack
from genie_diff_scanner.inventory.native import atomic_json


def campaign(out):
    # Reuse the exact audited child source closure, adding the actual integral
    # adapter and native unit-square mapping implementation explicitly.
    old=json.loads((ROOT/'audit/full-port-execution-2026-10-31/composition-res-linear/pilot-v1/identity.json').read_text())
    files=[Path(p) for p in old['files'] if '/src/' in p or '/config/' in p or '/data/' in p]
    files += [ROOT/'reference/res_linear_integrals.cxx',ROOT/'reference/catalogue_json.h',
              ROOT/'out/reference/res-linear-integrals-build-command.json',
              GENIE/'src/Physics/Resonance/XSection/ReinSehgalRESXSecWithCacheFast.cxx',
              GENIE/'src/Physics/Resonance/XSection/ReinSehgalRESXSecWithCacheFast.h',
              GENIE/'src/Framework/Conventions/Units.h',GENIE/'src/Framework/Utils/XSecSplineList.cxx']
    return DirectCampaign(out,ROOT/'out/reference/res_linear_integrals',files,genie=GENIE,timeout=180,
        native_profile='actual_RESXSec_Integral;bare_cache_disabled;empty_external_splines;shared_widths;actual_adaptive_child_diagnostics;no_cached_total_equivalence')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/'scripts/qualify_res_linear.py',ROOT/'scripts/validate_res_linear.py',ROOT/'scripts/direct_native_campaign.py',ROOT/'scripts/validate_coherent_ar_dependencies.py']
    paths += [ROOT/'src/genie_diff_scanner'/p for p in ('models/res_linear_integrals.py','models/res_linear.py','models/res_weak.py','models/res_bskln.py','models/res_weak_helicity.py','models/res_em.py','models/free_weak.py','models/native_dispatch.py','core/contracts.py','numerics/cubic.py')]
    profile=dict(sources={str(p):sha(p) for p in paths},rules=[[32,48],[48,80]],native_tolerances=[1e-8,1e-10],native_cap=1000000,
        value_gate=2e-6,refinement_value_gate=2e-7,refinement_gradient_gate=3e-6,
        scope='Six recorded E3 free muon CC/NC RESXSec fresh totals, normalized coefficients .7/1.3, distinct Wcut1.60/1.65; pilot only')
    ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==profile
    atomic_json(ip,profile)
    with Slot():
        import jax
        jax.config.update('jax_enable_x64',True)
        import jax.numpy as jnp
        import numpy as np
        from genie_diff_scanner.models import res_linear_integrals as model,res_linear as composition,res_weak as rs
        native=campaign(out)
    common={'parent:Normalise':1,'parent:LinearCoefficients-0':.7,'parent:LinearCoefficients-1':1.3,'rs:Wcut':1.60,'brs:Wcut':1.65,'integrator:gsl-max-eval':profile['native_cap']}
    rows=[[r,cc,hit,probe,3.,1.23,.2,1] for cc,hit,probe in ((0,2112,14),(1,2212,-14)) for r in (0,1,15)]
    native_records=[]
    for tol in profile['native_tolerances']:
        with Slot():
            overrides=common|{'integrator:gsl-relative-tolerance':tol};raw=native('RESXSec',rows,overrides);check_overrides(raw[0],overrides)
            for row in raw[1:]:
                for child,d in zip(row['children'],row['diagnostics']):
                    assert d['status']==0 and 0<=d['evaluations']<d['requested_cap']
                    assert np.isfinite(d['error']) and 0<=d['error']<=max(abs(d['value'])*tol*1.05,1e-30)
                    assert abs(d['value']-child)<=max(abs(child)*1e-12,1e-28)
                assert abs(row['value']-(.7*row['children'][0]+1.3*row['children'][1])/2)<=max(abs(row['value'])*3e-15,1e-28)
            native_records.append(raw);atomic_json(out/f'native-{tol:.0e}.json',dict(rows=rows,overrides=overrides,header=raw[0],native_rows=raw[1:]))
            print('RES native actual parent total/diagnostic passed',tol,flush=True)
    header=native_records[-1][0];c=constants(header);native_values=np.array([r['value'] for r in native_records[-1][1:]])
    coarse_native=np.array([r['value'] for r in native_records[0][1:]])
    native_refine=float(np.max(abs(native_values-coarse_native)/np.maximum(abs(native_values),1e-28)));assert native_refine<profile['value_gate']
    cases=[]
    for cc,current in enumerate(('CC','NC')):
        selected=rows[cc*3:cc*3+3];p=parameters(header,current);items=manifest(p);pr,_=composition.child_parameters(p,current=current);counts=rs.normalization_counts(pr,c)
        vector=jnp.array([i['nominal'] for i in items],dtype=jnp.float64);rules=[]
        for wo,qo in profile['rules']:
            path=out/f'{current}-{wo}-{qo}.npz';metadata=out/f'{current}-{wo}-{qo}.json'
            if path.exists():
                meta=json.loads(metadata.read_text());assert meta['sha256']==sha(path)
                with np.load(path) as a:value,jac=a['value'],a['jacobian'];np.testing.assert_array_equal(a['coordinates'],vector)
                print('RES saved total rule reused',current,wo,qo,flush=True)
            else:
                with Slot():
                    def fn(v):
                        pp=unpack(v,items)
                        return jnp.stack([model.integral(pp,r[4],current=current,probe=r[3],hit=r[2],resonance=r[0],counts=counts,
                            constants=c,normalise=True,w_order=wo,q_order=qo).total for r in selected])
                    stop=threading.Event()
                    def pulse():
                        while not stop.wait(15):print('RES total pure value/Jacobian active',current,wo,qo,'native checkpoint already saved',flush=True)
                    threading.Thread(target=pulse,daemon=True).start();print('RES total rule',current,wo,qo,len(items),'coordinates',flush=True)
                    try:value,jac=map(np.asarray,jax.jit(lambda v:(fn(v),jax.jacfwd(fn)(v)))(vector))
                    finally:stop.set()
                    np.savez(path,value=value,jacobian=jac,coordinates=np.asarray(vector));atomic_json(metadata,dict(sha256=sha(path),rows=selected,manifest=items,counts=counts))
            assert np.isfinite(value).all() and np.isfinite(jac).all();rules.append((value,jac))
        ref=native_values[cc*3:cc*3+3];scale=np.maximum(abs(ref),1e-28);coarse,fine=rules
        ve=float(np.max(abs(fine[0]-ref)/scale));vr=float(np.max(abs(fine[0]-coarse[0])/scale));gr=float(np.max(abs(fine[1]-coarse[1])*np.maximum(abs(np.asarray(vector)),.1)/scale[:,None]))
        result=dict(passed=bool(ve<profile['value_gate'] and vr<profile['refinement_value_gate'] and gr<profile['refinement_gradient_gate']),current=current,rows=selected,native=ref.tolist(),max_native_value=ve,value_refinement=vr,gradient_refinement=gr,coordinates=len(items))
        atomic_json(out/(current+'-comparison.json'),result);print('RES total comparison',current,result,flush=True);assert result['passed'];cases.append(result)
    assert profile['sources']=={str(p):sha(p) for p in paths}
    atomic_json(out/'summary.json',dict(passed=True,scope=profile['scope'],cases=cases,native_value_refinement=native_refine,native_identity=native.identity_hash,processing_identity=sha(ip),native_calls=native.calls,native_cached=native.cached,XML_derivatives_qualified=False))
    print('RES physical parent fresh-total pilot passed',flush=True)

if __name__=='__main__':main()
