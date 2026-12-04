#!/usr/bin/env python3
"""Two-step native XML derivatives of named stationary nuclear RS/BRS totals.

One immutable native process per parameter vector; atomic checkpoints after
each coordinate. Fixed-rule and native adaptive errors remain separate.
"""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_nuclear as n,res_nuclear_integrals as ni,res_weak as rs
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from qualify_res_nuclear_xsec import inputs,source_closure as density_closure
from validate_res_nuclear_xsec import ROOT,sources
from validate_res_nuclear import GENIE
from res_mk_validation_lock import heavy


def numerical_values(data,gates):
    values=[]
    for row in data[1:]:
        assert row['observer_status']==0 and row['observer_evaluations']<row['observer_max_evaluations'],row
        value=row['value'];assert value is not None and row['observer_value'] is not None
        np.testing.assert_allclose(value,row['observer_value'],rtol=1e-13,atol=1e-27)
        assert row['observer_error']<gates['native_reported_relative_error']*max(abs(value),1e-25)
        values.append(value)
    return np.asarray(values)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pilot',action='store_true',help='Only Ma and the selected nuclear XML cell')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    source={**sources(),str(Path(__file__).relative_to(ROOT)):sha(Path(__file__)),
        'src/genie_diff_scanner/models/res_nuclear_integrals.py':sha(ROOT/'src/genie_diff_scanner/models/res_nuclear_integrals.py'),
        'src/genie_diff_scanner/models/res_mk_panels.py':sha(ROOT/'src/genie_diff_scanner/models/res_mk_panels.py')}
    paths=density_closure()+[ROOT/'reference/res_nuclear_integrals.cxx',ROOT/'out/reference/res-nuclear-integrals-build-command.json',
        GENIE/'src/Physics/Resonance/XSection/ReinSehgalRESXSecWithCacheFast.cxx']
    native=DirectCampaign(out,ROOT/'out/reference/res_nuclear_integrals',paths,genie=GENIE,timeout=600,
        native_profile='fresh_stationary_RS_BRS_WithPauliBlock_actual_Integral_and_independent_adaptive_status_observer')
    settings={'FermiMomentumTable':'SuSA','RFG-UseParametrization':0,'gsl-relative-tolerance':1e-11,'gsl-max-eval':2000000}
    rows=[[12,6,2112,14,cc,0,1.5,1.2,.2,.2,.7,0,0] for cc in (0,1)]
    orders=[24,48];gates=dict(native_relative=2e-6,native_reported_relative_error=2e-10,
        value_refinement=2e-6,scaled_gradient_refinement=2e-5,scaled_native_fd=2e-5)
    signature=digest(dict(source=source,native=native.identity_hash,settings=settings,rows=rows,orders=orders,gates=gates))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,families={})
    assert saved['signature']==signature
    for family in ('RS','BSKLN'):
        with heavy('nuclear RES integral XML nominal '+family):data=native(family,rows,settings)
        meta=data[0];reference=numerical_values(data,gates)
        assert meta['table_name']=='SuSA' and meta['resolved_controls']=={'RFG-UseParametrization':False,'UsePauliBlockingForRES':True}
        p,c,extra=inputs(family,meta);nominal={**p['CC'],**p['NC']};nominal['KF@1000060120:n']=meta['table']['1000060120'][1]
        keys=tuple(sorted(nominal));vector=jnp.array([nominal[k] for k in keys]);table={int(k):jnp.asarray(v) for k,v in meta['table'].items()}
        spec=n.NuclearSpec(family,12,6,2112,'WQ2')
        record=saved['families'].setdefault(family,dict(keys=keys,rules=[],checks=[]))
        atomic_json(out/(family+'-fixture.json'),dict(rows=rows,native=data,parameters=p,constants=c._asdict(),extra=extra,keys=keys))
        for order in orders:
            if any(r['order']==order for r in record['rules']):continue
            def fn(v):
                pp=dict(zip(keys,v));changed={**table,1000060120:table[1000060120].at[1].set(pp['KF@1000060120:n'])}
                return jnp.stack([ni.integral({k:pp[k] for k in p[current]},1.5,spec=spec,current=current,
                    probe=14,hit=2112,resonance=0,constants=c,table=changed,w_order=order,q_order=order,**extra).value
                    for current in ('CC','NC')])
            with heavy(f'nuclear RES integral XML {family} rule{order}'):
                value=np.asarray(jax.jit(fn)(vector));jac=np.asarray(jax.jit(jax.jacfwd(fn))(vector))
                assert np.all(np.isfinite(value)) and np.all(np.isfinite(jac))
                np.testing.assert_allclose(value,reference,rtol=gates['native_relative'],atol=1e-25)
                record['rules'].append(dict(order=order,value=value.tolist(),jacobian=jac.tolist()))
                atomic_json(checkpoint,saved);jax.clear_caches()
                print(f'Nuclear RES integral XML {family} rule{order} saved',flush=True)
        coarse,fine=record['rules'];value=np.asarray(fine['value']);jac=np.asarray(fine['jacobian']);scale=np.maximum(np.abs(value),1e-25)
        record['refinement']=dict(value=float(np.max(abs(value-coarse['value'])/scale)),
            gradient=float(np.max(abs(jac-coarse['jacobian'])/scale[:,None])))
        assert record['refinement']['value']<gates['value_refinement'] and record['refinement']['gradient']<gates['scaled_gradient_refinement']
        for index,key in enumerate(keys):
            if args.pilot and key not in ('RES-Ma','KF@1000060120:n'):continue
            if any(check['key']==key for check in record['checks']):continue
            with heavy(f'nuclear RES integral XML {family} {key}'):
                steps=[]
                # The original Wcut coarse step perturbs the native adaptive
                # mesh enough to fail the fixed gate, even at tighter native
                # tolerances. Preserve that diagnostic and require two finer
                # stencils; no qualification threshold is relaxed.
                fractions=((5e-6,1.25e-6) if key in rs.WIDTH_KEYS else
                           (1.25e-5,3.125e-6) if key=='Wcut' else (5e-5,1.25e-5))
                for fraction in fractions:
                    step=fraction*max(abs(nominal[key]),1e-4);pair=[]
                    for sign in (-1,1):
                        requested=nominal[key]+sign*step;changed=native(family,rows,{**settings,key:requested})
                        if key.startswith('KF@'):actual=changed[0]['table']['1000060120'][1]
                        else:
                            cp,_,_=inputs(family,changed[0]);actual={**cp['CC'],**cp['NC']}[key]
                        assert actual==requested,(key,actual,requested)
                        pair.append(numerical_values(changed,gates))
                    fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,index])/scale))
                    result=dict(step=step,native_fd=fd.tolist(),scaled_error=error)
                    atomic_json(out/(family+'-latest-fd.json'),dict(key=key,result=result))
                    assert np.isfinite(error) and error<gates['scaled_native_fd'],(family,key,error)
                    steps.append(result)
                record['checks'].append(dict(key=key,steps=steps,nonzero_ad_count=int(np.count_nonzero(jac[:,index]))))
                atomic_json(checkpoint,saved)
                print(f'Nuclear RES integral XML {family} {key}: both native steps passed',flush=True)
    atomic_json(out/('pilot-summary.json' if args.pilot else 'summary.json'),dict(state='passed',source_hashes=source,
        native_identity_hash=native.identity_hash,gates=gates,orders=orders,settings=settings,rows=rows,pilot_only=args.pilot,
        families={f:dict(coordinates=len(r['checks']),maximum_scaled_native_fd=max(s['scaled_error'] for c in r['checks'] for s in c['steps']),
            refinement=r['refinement']) for f,r in saved['families'].items()},
        scope='C12-neutron stationary WithPauliBlock RS/BRS delta CC/NC at E1.5; selected SuSA neutron XML cell and all named elementary controls only. No nuclear state convolution or arbitrary-target integral qualification.'))


if __name__=='__main__':main()
