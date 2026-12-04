#!/usr/bin/env python3
"""Bounded development pilot for stationary blocked MK integrals.

Native child XSec remains the independent response provider. No adaptive-GSL
total acceptance follows from a finite deterministic rule.
"""
import argparse,json,contextlib,threading,time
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
from res_mk_validation_lock import heavy


@contextlib.contextmanager
def progress(label):
    started=time.monotonic();stop=threading.Event()
    def heartbeat():
        while not stop.wait(20):print(f'Nuclear MK {label}: active {time.monotonic()-started:.0f}s',flush=True)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    try:yield
    finally:stop.set();thread.join()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--orders',nargs=2,default=['12,16,16','24,32,32'],help='Two W,Q²,pion order triples')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    source={**sources(),str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    for name in ('res_nuclear_mk_integrals','res_nuclear_integrals','res_mk_integrals','res_mk_panels'):
        path='src/genie_diff_scanner/models/'+name+'.py';source[path]=sha(ROOT/path)
    paths=source_closure()+[ROOT/'reference/res_nuclear_mk_integrals.cxx',ROOT/'out/reference/res-nuclear-mk-integrals-build-command.json',
        GENIE/'src/Physics/Resonance/XSection/SPPXSec.cxx',GENIE/'src/Physics/Resonance/XSection/SPPXSecWithCache.cxx']
    native=DirectCampaign(out,ROOT/'out/reference/res_nuclear_mk_integrals',paths,genie=GENIE,timeout=600,
        native_profile='stationary_WithPauliBlock_MK_deterministic_native_3D_density_quadrature')
    cases=[dict(channel=2,probe=14,hit=2112,current='CC',profile='native_total'),
           dict(channel=4,probe=14,hit=2212,current='NC',profile='supported_integral')]
    orders=[tuple(map(int,x.split(','))) for x in args.orders]
    assert all(len(x)==3 and min(x)>=2 for x in orders)
    gates=dict(native_relative=2e-8,value_refinement=2e-6,scaled_gradient_refinement=2e-5)
    settings={'FermiMomentumTable':'SuSA','RFG-UseParametrization':0,'Wcut':1.7,'MK-WMax':1.55}
    signature=digest(dict(source=source,native=native.identity_hash,cases=cases,orders=orders,gates=gates,settings=settings))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,cases=[])
    assert saved['signature']==signature
    for index,case in enumerate(cases):
        if index==len(saved['cases']):saved['cases'].append(dict(case=case,rules=[]))
        record=saved['cases'][index]
        for order in orders:
            if any(r['order']==list(order) for r in record['rules']):continue
            row=[12,6,case['hit'],case['probe'],int(case['current']=='NC'),case['channel'],1.5,*order,6 if case['profile']=='native_total' else 7]
            with heavy(f'nuclear MK native {case["profile"]} rule{order}'):
                data=native('MK',[row],settings)
            meta,result=data;assert result['finite'] and result['valid_process'] and result['integration_error'] is None
            assert meta['table_name']=='SuSA' and meta['resolved_controls']=={'RFG-UseParametrization':False,'UsePauliBlockingForRES':True}
            p,c,extra=inputs('MK',meta);pars=p[case['current']];table={int(k):jnp.asarray(v) for k,v in meta['table'].items()}
            species=int(case['hit']==2112);keys=('RES-Ma','RES-Mv','KF@1000060120:'+('n' if species else 'p'))
            vector=jnp.asarray([pars['RES-Ma'],pars['RES-Mv'],table[1000060120][species]])
            spec=n.NuclearSpec('MK',12,6,case['hit'],'WQ2ctp');method=getattr(ni,case['profile'])
            def fn(v):
                pp={**pars,'RES-Ma':v[0],'RES-Mv':v[1]};changed={**table,1000060120:table[1000060120].at[species].set(v[2])}
                return method(pp,1.5,spec=spec,channel=case['channel'],probe=case['probe'],constants=c,table=changed,
                    integrator_wcut=meta['integrator_registry']['Wcut']['value'],w_order=order[0],q_order=order[1],pion_order=order[2],**extra).value
            atomic_json(out/f'case-{index}-fixture.json',dict(case=case,native=data,parameters=p,constants=c._asdict(),extra=extra,keys=keys))
            with heavy(f'nuclear MK pure {case["profile"]} rule{order}'):
                with progress(f'{case["profile"]} rule{order} value'):
                    value=float(jax.jit(fn)(vector))
                atomic_json(out/f'case-{index}-latest-value.json',dict(order=order,value=value if np.isfinite(value) else None))
                print(f'Nuclear MK {case["profile"]} rule{order} value checkpoint {value:.12g}',flush=True)
                with progress(f'{case["profile"]} rule{order} three-coordinate gradient'):
                    gradient=np.asarray(jax.jit(jax.jacfwd(fn))(vector))
                latest=dict(order=order,value=value if np.isfinite(value) else None,
                    gradient=[float(x) if np.isfinite(x) else None for x in gradient],native=result['value'])
                atomic_json(out/f'case-{index}-latest-rule.json',latest)
                assert np.isfinite(value) and np.all(np.isfinite(gradient))
                error=abs(value-result['value'])/max(abs(result['value']),1e-25)
                assert error<gates['native_relative'],(case,order,error)
                record['rules'].append(dict(**latest,native_relative=error));atomic_json(checkpoint,saved);jax.clear_caches()
                print(f'Nuclear MK {case["profile"]} rule{order}: value {value:.12g}, native {error:.3g}',flush=True)
        coarse,fine=record['rules'];scale=max(abs(fine['value']),1e-25)
        record['refinement']=dict(value=abs(fine['value']-coarse['value'])/scale,
             gradient=float(np.max(abs(np.asarray(fine['gradient'])-coarse['gradient'])/scale)))
        atomic_json(checkpoint,saved)
        assert record['refinement']['value']<gates['value_refinement'] and record['refinement']['gradient']<gates['scaled_gradient_refinement'],record
    atomic_json(out/'summary.json',dict(state='passed_bounded_pilot',source_hashes=source,native_identity_hash=native.identity_hash,
        gates=gates,orders=orders,cases=saved['cases'],scope='Two C12 stationary E1.5 MK profiles, deterministic native density values and three-coordinate pure refinement only; no native XML derivative or adaptive-total qualification.'))


if __name__=='__main__':main()
