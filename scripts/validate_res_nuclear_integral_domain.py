#!/usr/bin/env python3
"""Bounded value/refinement domain for stationary nuclear RS/BRS integrals."""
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
from validate_res_nuclear_xsec import ROOT,sources,INPUTS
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
    paths+=list((GENIE/'data/evgen/rein_sehgal/res').glob('*scaling_factors.dat'))
    native=DirectCampaign(out,ROOT/'out/reference/res_nuclear_integrals',paths,genie=GENIE,timeout=600,
        native_profile='fresh_stationary_RS_BRS_WithPauliBlock_flavor_target_value_domain')
    settings={'FermiMomentumTable':'SuSA','RFG-UseParametrization':0,'gsl-relative-tolerance':1e-9,'gsl-max-eval':1000000}
    rows=[]
    for flavor,(a,z) in zip((12,14,16),((12,6),(40,18),(13,6))):
        for sign in (1,-1):
            for current in (0,1):rows.append([a,z,2112 if sign>0 else 2212,sign*flavor,current,0,5.,1.2,.2,.2,.7,0,0])
    for sign in (1,-1):rows.append([12,6,2112 if sign>0 else 2212,sign*16,0,0,2.,1.2,.2,.2,.7,0,0])
    orders=[32,64];gates=dict(native_relative=2e-6,value_refinement=2e-6)
    tau={str(sign*16):np.loadtxt(GENIE/('data/evgen/rein_sehgal/res/'+('nutau' if sign>0 else 'nutaubar')+'_xsec_scaling_factors.dat')).T.tolist() for sign in (1,-1)}
    signature=digest(dict(source=source,native=native.identity_hash,rows=rows,orders=orders,gates=gates,settings=settings,tau=tau))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,families={})
    assert saved['signature']==signature
    for family in ('RS','BSKLN'):
        with heavy('nuclear RES integral domain native '+family):data=native(family,rows,settings)
        meta=data[0];assert meta['table_name']=='SuSA' and meta['resolved_controls']=={'RFG-UseParametrization':False,'UsePauliBlockingForRES':True}
        p,c,extra=inputs(family,meta);table={int(k):jnp.asarray(v) for k,v in meta['table'].items()}
        record=saved['families'].setdefault(family,[])
        atomic_json(out/(family+'-fixture.json'),dict(rows=rows,native=data,parameters=p,constants=c._asdict(),extra=extra,tau_tables=tau))
        for index,(row,ref) in enumerate(zip(rows,data[1:])):
            if index==len(record):record.append(dict(row=row,rules=[]))
            item=record[index];a,z,hit,probe,cc,resonance,energy,*_=row;current='NC' if cc else 'CC'
            assert ref['observer_status']==0 and (ref['observer_evaluations']<ref['observer_max_evaluations'] or ref['value']==0),ref
            np.testing.assert_allclose(ref['value'],ref['observer_value'],rtol=1e-13,atol=1e-27)
            assert ref['observer_error']<gates['native_relative']*max(abs(ref['value']),1e-25)
            spec=n.NuclearSpec(family,a,z,hit,'WQ2')
            for order in orders:
                if any(r['order']==order for r in item['rules']):continue
                with heavy(f'nuclear RES integral domain {family} case{index+1}/{len(rows)} rule{order}'):
                    def fn(e):return ni.integral(p[current],e,spec=spec,current=current,probe=probe,hit=hit,resonance=resonance,
                        constants=c,table=table,tau_table=tau.get(str(probe)),w_order=order,q_order=order,**extra).value
                    value=float(jax.jit(fn)(energy));assert np.isfinite(value)
                    item['rules'].append(dict(order=order,value=value));atomic_json(checkpoint,saved);jax.clear_caches()
                    print(f'Nuclear RES domain {family} {index+1}/{len(rows)} rule{order}: {value:.12g}',flush=True)
            coarse,fine=(r['value'] for r in item['rules']);scale=max(abs(ref['value']),1e-25)
            item['checks']=dict(native_relative=abs(fine-ref['value'])/scale,value_refinement=abs(fine-coarse)/scale)
            atomic_json(checkpoint,saved)
            assert all(item['checks'][key]<gate for key,gate in gates.items()),(family,row,item)
    atomic_json(out/'summary.json',dict(state='passed',source_hashes=source,native_identity_hash=native.identity_hash,
        orders=orders,gates=gates,cases=sum(map(len,saved['families'].values())),
        maximum_native_relative=max(x['checks']['native_relative'] for xs in saved['families'].values() for x in xs),
        maximum_value_refinement=max(x['checks']['value_refinement'] for xs in saved['families'].values() for x in xs),
        scope='Value-only stationary delta RS/BRS C12 electron, Ar40 muon, C13 tau, both signs/current at E5 plus four E2 tau CC physical zeros. No additional derivative domain or nuclear convolution.'))


if __name__=='__main__':main()
