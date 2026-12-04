#!/usr/bin/env python3
"""Bounded stationary RS/BRS integral pilot with independent native status.

Native adaptive totals and the source-equivalent observer are retained with
their errors, evaluation counts and status. Rules/checkpoints are immutable.
"""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_nuclear as n,res_nuclear_integrals as ni
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from qualify_res_nuclear_xsec import inputs,source_closure as density_closure
from validate_res_nuclear_xsec import ROOT,sources
from validate_res_nuclear import GENIE
from res_mk_validation_lock import heavy


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    source={**sources(),str(Path(__file__).relative_to(ROOT)):sha(Path(__file__)),
        'src/genie_diff_scanner/models/res_nuclear_integrals.py':sha(ROOT/'src/genie_diff_scanner/models/res_nuclear_integrals.py'),
        'src/genie_diff_scanner/models/res_mk_panels.py':sha(ROOT/'src/genie_diff_scanner/models/res_mk_panels.py')}
    paths=density_closure()+[ROOT/'reference/res_nuclear_integrals.cxx',ROOT/'out/reference/res-nuclear-integrals-build-command.json',
        GENIE/'src/Physics/Resonance/XSection/ReinSehgalRESXSecWithCacheFast.cxx']
    native=DirectCampaign(out,ROOT/'out/reference/res_nuclear_integrals',paths,genie=GENIE,timeout=300,
        native_profile='fresh_stationary_RS_BRS_WithPauliBlock_actual_Integral_and_independent_adaptive_status_observer')
    settings={'FermiMomentumTable':'SuSA','RFG-UseParametrization':0,'gsl-relative-tolerance':1e-9,'gsl-max-eval':1000000}
    cases=[dict(family=f,current=current,probe=14,hit=2112,resonance=0,energy=1.5) for f in ('RS','BSKLN') for current in ('CC','NC')]
    orders=[24,48];gates=dict(native_relative=2e-6,value_refinement=2e-6,scaled_gradient_refinement=2e-5)
    signature=digest(dict(source=source,native=native.identity_hash,settings=settings,cases=cases,orders=orders,gates=gates))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,cases=[])
    assert saved['signature']==signature
    for index,case in enumerate(cases):
        family=case['family'];current=case['current'];row=[12,6,case['hit'],case['probe'],int(current=='NC'),case['resonance'],case['energy'],1.2,.2,.2,.7,0,0]
        with heavy(f'nuclear RES native integral {index+1}/{len(cases)}'):
            data=native(family,[row],settings)
        meta,result=data;atomic_json(out/f'case-{index}-native.json',data)
        assert result['observer_status']==0 and result['observer_evaluations']<result['observer_max_evaluations']
        assert result['value'] is not None and result['observer_value'] is not None
        np.testing.assert_allclose(result['value'],result['observer_value'],rtol=1e-13,atol=1e-27)
        assert result['observer_error']<gates['native_relative']*abs(result['value'])
        p,c,extra=inputs(family,meta);parameters=p[current];keys=tuple(sorted(parameters))+('selected-kF',)
        spec=n.NuclearSpec(family,12,6,case['hit'],'WQ2');table={int(k):jnp.asarray(v) for k,v in meta['table'].items()}
        kf,pdg=n.fermi_momentum(spec,table);species=0 if case['hit']==2212 else 1
        vector=jnp.array([parameters[k] for k in keys[:-1]]+[float(kf)])
        if index==len(saved['cases']):saved['cases'].append(dict(case=case,keys=keys,rules=[]))
        record=saved['cases'][index]
        for order in orders:
            if any(r['order']==order for r in record['rules']):continue
            def fn(v):
                pars=dict(zip(keys[:-1],v[:-1]));changed={**table,pdg:table[pdg].at[species].set(v[-1])}
                return ni.integral(pars,case['energy'],spec=spec,current=current,probe=case['probe'],hit=case['hit'],
                    resonance=case['resonance'],constants=c,table=changed,w_order=order,q_order=order,**extra).value
            with heavy(f'nuclear RES integral rule{order} case{index+1}/{len(cases)}'):
                value=float(jax.jit(fn)(vector));gradient=np.asarray(jax.jit(jax.jacfwd(fn))(vector))
                atomic_json(out/f'case-{index}-latest-rule.json',dict(order=order,
                    value=value if np.isfinite(value) else None,
                    gradient=[float(x) if np.isfinite(x) else None for x in gradient],
                    finite=bool(np.isfinite(value) and np.all(np.isfinite(gradient)))))
                assert np.isfinite(value) and np.all(np.isfinite(gradient))
                entry=dict(order=order,value=value,gradient=gradient.tolist(),native=result['value'],
                           native_relative_error=abs(value-result['value'])/max(abs(result['value']),1e-25))
                record['rules'].append(entry);atomic_json(checkpoint,saved);jax.clear_caches()
                print(f'Nuclear RES {family} {current} rule{order}: value {value:.12g}, native relative {entry["native_relative_error"]:.3g}',flush=True)
        coarse,fine=record['rules'];scale=max(abs(fine['value']),1e-25)
        checks=dict(native_relative=fine['native_relative_error'],value_refinement=abs(fine['value']-coarse['value'])/scale,
            scaled_gradient_refinement=float(np.max(np.abs(np.asarray(fine['gradient'])-coarse['gradient'])/scale)))
        record['checks']=checks;atomic_json(checkpoint,saved)
        assert all(checks[k]<gates[k] for k in gates),(case,checks,gates)
    atomic_json(out/'summary.json',dict(state='passed_bounded_pilot',source_hashes=source,native_identity_hash=native.identity_hash,
        cases=saved['cases'],orders=orders,gates=gates,scope='Four stationary C12 delta RS/BRS CC/NC integrals at E1.5 with explicit SuSA. Value/native status and rule refinement only; native XML derivatives and broader domains remain unqualified.'))


if __name__=='__main__':main()
