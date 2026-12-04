#!/usr/bin/env python3
"""All represented XML partials of the bounded stationary nuclear MK totals.

Native deterministic quadrature of unchanged linked XSec is the oracle.
The fine accepted rule supplies independent native finite differences;
all pure columns must first pass higher-rule refinement. GF's exact quadratic
dependence permits larger central steps without truncation error.
"""
import argparse,json,shutil
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_nuclear as n,res_nuclear_mk_integrals as ni
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from qualify_res_nuclear_xsec import inputs,source_closure
from validate_res_nuclear_xsec import ROOT,sources
from validate_res_nuclear import GENIE
from validate_res_nuclear_mk_integrals import progress
from res_mk_validation_lock import heavy

CASES=(dict(channel=2,probe=14,hit=2112,current='CC',profile='native_total'),
       dict(channel=4,probe=14,hit=2212,current='NC',profile='supported_integral'))


def rows(order):
    return [[12,6,c['hit'],c['probe'],int(c['current']=='NC'),c['channel'],1.5,*order,
             6 if c['profile']=='native_total' else 7] for c in CASES]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pilot',action='store_true',help='Only Ma and both selected nuclear cells')
    parser.add_argument('--seed',type=Path,help='Verified unchanged-production prior two-rule checkpoint')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    source={**sources(),str(Path(__file__).relative_to(ROOT)):sha(Path(__file__)),
        'scripts/validate_res_nuclear_mk_integrals.py':sha(ROOT/'scripts/validate_res_nuclear_mk_integrals.py')}
    for name in ('res_nuclear_mk_integrals','res_nuclear_integrals','res_mk_integrals','res_mk_panels'):
        path='src/genie_diff_scanner/models/'+name+'.py';source[path]=sha(ROOT/path)
    paths=source_closure()+[ROOT/'reference/res_nuclear_mk_integrals.cxx',ROOT/'out/reference/res-nuclear-mk-integrals-build-command.json',
        GENIE/'src/Physics/Resonance/XSection/SPPXSec.cxx',GENIE/'src/Physics/Resonance/XSection/SPPXSecWithCache.cxx']
    native=DirectCampaign(out,ROOT/'out/reference/res_nuclear_mk_integrals',paths,genie=GENIE,timeout=600,
        native_profile='stationary_WithPauliBlock_MK_deterministic_native_3D_density_quadrature')
    orders=[(24,32,32),(40,48,48)];coupling_order=(56,64,64)
    settings={'FermiMomentumTable':'SuSA','RFG-UseParametrization':0,'Wcut':1.7,'MK-WMax':1.55}
    gates=dict(native_relative=2e-8,value_refinement=2e-6,scaled_gradient_refinement=2e-5,scaled_native_fd=2e-5)
    gf_fractions=(1e-2,2.5e-3)
    signature=digest(dict(source=source,native=native.identity_hash,cases=CASES,orders=orders,coupling_order=coupling_order,gf_fractions=gf_fractions,gates=gates,settings=settings))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,cases=[],checks=[])
    assert saved['signature']==signature
    if args.seed and not checkpoint.exists():
        seed=args.seed.resolve();oldsource=json.loads((seed/'source-lock.json').read_text())
        own=str(Path(__file__).relative_to(ROOT))
        assert {k:v for k,v in source.items() if k!=own}=={k:v for k,v in oldsource.items() if k!=own}
        assert digest(json.loads((seed/'identity.json').read_text()))==native.identity_hash
        old=json.loads((seed/'progress.json').read_text())
        oldbase=dict(source=oldsource,native=native.identity_hash,cases=CASES,orders=orders,gates=gates,settings=settings)
        assert old['signature'] in (digest(oldbase),digest(dict(oldbase,coupling_order=coupling_order)))
        assert not any(check['key']=='FermiConstant' for check in old['checks'])
        saved['cases']=old['cases']
        saved['checks']=old['checks']
        for record in saved['cases']:record.pop('refinement',None)
        for path in (seed/'cache').iterdir():
            target=out/'cache'/path.name
            if path.is_file():shutil.copy2(path,target)
            elif path.is_dir():shutil.copytree(path,target,dirs_exist_ok=True)
        atomic_json(out/'checkpoint-source-bridge.json',dict(passed=True,seed=str(seed),old_source=oldsource,new_source=source,
            reused_rules=sum(len(c['rules']) for c in saved['cases']),production_unchanged=True,
            reused_passed_columns=len(saved['checks']),
            change='Unchanged production/rules/gates; GF exact quadratic homogeneity uses1%/0.25% central stencils to avoid tiny-step native summation cancellation. Other stencils unchanged.'))
        atomic_json(checkpoint,saved)
    with heavy('nuclear MK XML nominal native'):data=native('MK',rows(orders[-1]),settings)
    meta=data[0];assert all(r['finite'] and r['valid_process'] for r in data[1:])
    assert meta['table_name']=='SuSA' and meta['resolved_controls']=={'RFG-UseParametrization':False,'UsePauliBlockingForRES':True}
    p,c,extra=inputs('MK',meta);table={int(k):jnp.asarray(v) for k,v in meta['table'].items()}
    nominal={**p['CC'],**p['NC'],'Wcut':meta['integrator_registry']['Wcut']['value'],
             'KF@1000060120:p':meta['table']['1000060120'][0],'KF@1000060120:n':meta['table']['1000060120'][1]}
    keys=tuple(sorted(nominal));vector=jnp.asarray([nominal[k] for k in keys]);saved['keys']=keys
    atomic_json(out/'fixture.json',dict(native=data,parameters=p,constants=c._asdict(),extra=extra,keys=keys,orders=orders,settings=settings))
    for index,case in enumerate(CASES):
        if index==len(saved['cases']):saved['cases'].append(dict(case=case,rules=[]))
        record=saved['cases'][index];spec=n.NuclearSpec('MK',12,6,case['hit'],'WQ2ctp');method=getattr(ni,case['profile'])
        for order in orders:
            if any(r['order']==list(order) for r in record['rules']):continue
            def fn(v):
                pp=dict(zip(keys,v));pars={k:pp[k] for k in p[case['current']]}
                changed={**table,1000060120:jnp.stack((pp['KF@1000060120:p'],pp['KF@1000060120:n']))}
                return method(pars,1.5,spec=spec,channel=case['channel'],probe=case['probe'],constants=c,table=changed,
                    integrator_wcut=pp['Wcut'],w_order=order[0],q_order=order[1],pion_order=order[2],**extra).value
            with heavy(f'nuclear MK XML all-column reverse AD {case["profile"]} rule{order}'):
                with progress(f'{case["profile"]} rule{order} all{len(keys)} XML columns'):
                    value,gradient=jax.jit(jax.value_and_grad(fn))(vector);value=float(value);gradient=np.asarray(gradient)
                atomic_json(out/f'case-{index}-latest-rule.json',dict(order=order,value=value if np.isfinite(value) else None,
                    gradient=[float(x) if np.isfinite(x) else None for x in gradient]))
                assert np.isfinite(value) and np.all(np.isfinite(gradient))
                record['rules'].append(dict(order=order,value=value,gradient=gradient.tolist()))
                atomic_json(checkpoint,saved);jax.clear_caches()
                print(f'Nuclear MK XML {case["profile"]} rule{order} all{len(keys)} columns saved',flush=True)
        coarse,fine=record['rules'];scale=max(abs(fine['value']),1e-25)
        np.testing.assert_allclose(fine['value'],data[index+1]['value'],rtol=gates['native_relative'],atol=1e-25)
        # The pinned model reads GF only in its final squared prefactor.
        # Compare actual reverse AD with that exact identity before using it
        # to refine the small-coordinate derivative through a finer value rule.
        gf_index=keys.index('FermiConstant');gf=nominal['FermiConstant']
        for rule in record['rules']:
            np.testing.assert_allclose(rule['gradient'][gf_index],2*rule['value']/gf,rtol=2e-13,atol=1e-25)
        if 'coupling_refinement' not in record:
            def coupling_value():
                return method(p[case['current']],1.5,spec=spec,channel=case['channel'],probe=case['probe'],
                    constants=c,table=table,integrator_wcut=nominal['Wcut'],w_order=coupling_order[0],
                    q_order=coupling_order[1],pion_order=coupling_order[2],**extra).value
            with heavy(f'nuclear MK XML exact GF refinement {case["profile"]} rule{coupling_order}'):
                with progress(f'{case["profile"]} GF scalar refinement'):
                    higher=float(jax.jit(coupling_value)())
                assert np.isfinite(higher)
                record['coupling_refinement']=dict(order=coupling_order,value=higher,gradient=2*higher/gf,
                    scaled_error=abs(2*higher/gf-fine['gradient'][gf_index])/scale)
                atomic_json(checkpoint,saved);jax.clear_caches()
        ordinary=np.abs(np.asarray(fine['gradient'])-coarse['gradient'])/scale
        ordinary[gf_index]=record['coupling_refinement']['scaled_error']
        record['refinement']=dict(value=abs(fine['value']-coarse['value'])/scale,
            gradient=float(np.max(ordinary)),per_coordinate=dict(zip(keys,ordinary.tolist())))
        atomic_json(checkpoint,saved)
        assert record['refinement']['value']<gates['value_refinement'] and record['refinement']['gradient']<gates['scaled_gradient_refinement'],record['refinement']
    jac=np.asarray([r['rules'][-1]['gradient'] for r in saved['cases']]);scale=np.maximum(abs(np.asarray([r['rules'][-1]['value'] for r in saved['cases']])),1e-25)
    for index,key in enumerate(keys):
        if args.pilot and key not in ('RES-Ma','KF@1000060120:n','KF@1000060120:p'):continue
        if any(check['key']==key for check in saved['checks']):continue
        steps=[]
        with heavy(f'nuclear MK integral XML {index+1}/{len(keys)} {key}'):
            for fraction in (gf_fractions if key=='FermiConstant' else (5e-5,1.25e-5)):
                step=fraction*(abs(nominal[key]) if key=='FermiConstant' else max(abs(nominal[key]),1e-4));pair=[]
                for sign in (-1,1):
                    requested=nominal[key]+sign*step;changed=native('MK',rows(orders[-1]),{**settings,key:requested})
                    assert all(r['finite'] for r in changed[1:])
                    if key.startswith('KF@'):actual=changed[0]['table']['1000060120'][key.endswith(':n')]
                    elif key=='Wcut':actual=changed[0]['integrator_registry']['Wcut']['value']
                    else:
                        cp,_,_=inputs('MK',changed[0]);actual={**cp['CC'],**cp['NC']}[key]
                    assert actual==requested,(key,actual,requested)
                    pair.append(np.asarray([r['value'] for r in changed[1:]]))
                fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,index])/scale))
                latest=dict(step=step,native_fd=fd.tolist(),scaled_error=error)
                atomic_json(out/'latest-fd.json',dict(key=key,result=latest))
                assert np.isfinite(error) and error<gates['scaled_native_fd'],(key,error)
                steps.append(latest)
            saved['checks'].append(dict(key=key,steps=steps,nonzero_ad_count=int(np.count_nonzero(jac[:,index]))))
            atomic_json(checkpoint,saved)
            print(f'Nuclear MK integral XML {key}: both steps passed',flush=True)
    atomic_json(out/('pilot-summary.json' if args.pilot else 'summary.json'),dict(state='passed',pilot_only=args.pilot,
        source_hashes=source,native_identity_hash=native.identity_hash,coordinates=len(saved['checks']),gates=gates,orders=orders,
        maximum_scaled_native_fd=max(s['scaled_error'] for check in saved['checks'] for s in check['steps']),
        cases=saved['cases'],scope='C12 stationary E1.5 blocked3D MK CC fresh-total and NC supported-density integrals; selected elementary/integrator and twoSuSA cells only. No adaptive-GSL total,4D-equivalence or nuclear-convolution acceptance.'))


if __name__=='__main__':main()
