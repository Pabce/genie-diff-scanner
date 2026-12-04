#!/usr/bin/env python3
"""Direct native fixed-state RES multiplier/Pauli pilot and table XML checks.

Each immutable native parameter vector is checkpointed separately. This layer
compares the multiplier to native nuclear/free calls at the same state; it does
not promote a nuclear momentum convolution or cached RES total.
"""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_nuclear as n
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from validate_res_mk import source_closure as mk_closure,GENIE
from res_mk_validation_lock import heavy

ROOT=Path(__file__).resolve().parents[1]
NUCLEI=(1000010020,1000020040,1000030060,1000060120,1000080160,1000120240,
        1000140280,1000180400,1000200400,1000260560,1000280580,1000501200,
        1000731810,1000822080)


def source_closure():
    paths=mk_closure()+[ROOT/'reference/res_nuclear.cxx',ROOT/'out/reference/res-nuclear-build-command.json']
    for name in ('ReinSehgalRESPXSec','BSKLNBaseRESPXSec2014','BergerSehgalRESPXSec2014'):
        paths.extend((GENIE/'src/Physics/Resonance/XSection').glob(name+'.*'))
    for name in ('NuclearUtils','FermiMomentumTable','FermiMomentumTablePool'):
        paths.extend((GENIE/'src/Physics/NuclearState').glob(name+'.*'))
    return paths


def rows(family):
    result=[]
    # This target matrix consumes every Default or SuSA table cell, with
    # nearest-Z requests also present; C13 specifically tests an absent isotope.
    for i,pdg in enumerate((*NUCLEI,1000060130)):
        a=(pdg//10)%1000;z=(pdg//10000)%1000
        for hit in (2212,2112):
            for current in (0,1):
                for sign in (1,-1):
                    probe=sign*(12,14,16)[i%3]
                    if family=='MK':
                        index=({(0,1,2212):1,(0,1,2112):2,(0,-1,2212):9,(0,-1,2112):8,
                                (1,1,2212):4,(1,1,2112):6,(1,-1,2212):11,(1,-1,2112):13})[current,sign,hit]
                    else:index=0
                    for w,q2 in ((1.075,.01),(1.0785,.01),(1.10,.01),(1.15,.03),(1.30,.1),(1.50,.6)):
                        for dim in ((3,4) if family=='MK' else (2,)):
                            result.append([a,z,hit,probe,current,index,20.,w,q2,.2,.7,dim,0])
    return result


def factors(family,points,meta,table=None):
    table={int(k):tuple(v) for k,v in meta['table'].items()} if table is None else table
    mass=meta['masses'];reg=meta['resolved_controls'];parameterized=reg['RFG-UseParametrization'];pauli=reg['UsePauliBlockingForRES']
    pion=(mass['111']+mass['211']+mass['-211'])/3 if family=='MK' else meta['charged_pion_constant']
    selected=[];counts=[];active=[];masses=[];ws=[];qs=[]
    for row in points:
        a,z,hit,probe,current,index,e,w,q,ct,phi,dim,skip=row
        spec=n.NuclearSpec(family,a,z,hit,'WQ2ctp' if dim==3 else 'WQ2ctpphi' if dim==4 else 'WQ2',use_pauli=pauli,use_parametrization=parameterized)
        m=(mass['2212']+mass['2112'])/2 if family=='MK' else mass[str(hit)]
        kf,_=n.fermi_momentum(spec,table)
        selected.append(1. if kf is None else kf);counts.append(spec.count)
        active.append(spec.pauli_active);masses.append(m);ws.append(w);qs.append(q)
    factor=n.pauli_factor(jnp.asarray(ws),jnp.asarray(qs),jnp.stack(selected),
                          family=family,nucleon_mass=jnp.asarray(masses),pion_mass=pion)
    return jnp.asarray(counts)*jnp.where(jnp.asarray(active),factor.value,1.)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--xml',action='store_true');parser.add_argument('--table',choices=('Default','SuSA'),default='SuSA');args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    source={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'src/genie_diff_scanner/models/res_nuclear.py',ROOT/'src/genie_diff_scanner/models/nuclear_general.py')}
    build=json.loads((ROOT/'out/reference/res-nuclear-build-receipt.json').read_text())
    assert build['source_sha256']==sha(ROOT/'reference/res_nuclear.cxx') and build['binary_sha256']==sha(ROOT/'out/reference/res_nuclear')
    native=DirectCampaign(out,ROOT/'out/reference/res_nuclear',source_closure(),genie=GENIE,
        native_profile='WithPauliBlock_fixed_stationary_on_shell_native_density_paired_assume_free_no_skip')
    signature=digest(dict(source=source,native_identity=native.identity_hash,table=args.table,rows={f:rows(f) for f in ('RS','BSKLN','MK')}))
    progress=out/'progress.json';saved=json.loads(progress.read_text()) if progress.exists() else dict(signature=signature,pilots={},xml=[])
    assert saved['signature']==signature
    for family in ('RS','BSKLN','MK'):
        points=rows(family)
        for parameterized in (False,True):
            label=family+('-param' if parameterized else '-table')
            with heavy('nuclear RES '+label):
                data=native(family,points,{'RFG-UseParametrization':int(parameterized),'FermiMomentumTable':args.table})
                meta=data[0];assert meta['resolved_controls']['UsePauliBlockingForRES'] is True
                assert meta['resolved_controls']['RFG-UseParametrization'] is parameterized
                assert meta['table_name']==args.table and meta['table_fallback_allowed'] is False
                # The multiplier is small; vectorization is over native states,
                # with explicit table inputs rather than constant-folded physics.
                table={int(k):jnp.asarray(v) for k,v in meta['table'].items()}
                value=np.asarray(jax.jit(lambda t:factors(family,points,meta,t))(table))
                full=np.array([x['value'] for x in data[1:]],dtype=float);free=np.array([x['free_value'] for x in data[1:]],dtype=float)
                assert np.all(np.isfinite(full)) and np.all(np.isfinite(free))
                prediction=value*free
                np.testing.assert_allclose(prediction,full,rtol=2e-10,atol=1e-27)
                relative=np.abs(prediction-full)/np.maximum(np.abs(full),1e-25)
                saved['pilots'][label]=dict(rows=len(points),nonzero=int(np.count_nonzero(free)),maximum_relative_error=float(relative.max()),parameters=meta['table'],use_parametrization=parameterized)
                atomic_json(out/(label+'-fixture.json'),dict(rows=points,native=data,factors=value.tolist()))
                atomic_json(progress,saved);jax.clear_caches()
                print(f'Nuclear RES {label}: {len(points)} rows passed, max relative {relative.max():.3g}',flush=True)
        if args.xml:
            fixture=json.loads((out/(family+'-table-fixture.json')).read_text());meta=fixture['native'][0]
            table={int(k):jnp.asarray(v) for k,v in meta['table'].items()}
            nominal=np.array([r['value'] for r in fixture['native'][1:]],dtype=float)
            free=np.array([r['free_value'] for r in fixture['native'][1:]],dtype=float)
            for pdg,pair in sorted(table.items()):
                for species in (0,1):
                    key=f'KF@{pdg}:'+('p' if species==0 else 'n')
                    if any(r['family']==family and r['key']==key for r in saved['xml']):continue
                    with heavy('nuclear RES XML '+family+' '+key):
                        initial=float(pair[species])
                        def fn(cell):
                            changed={**table,pdg:table[pdg].at[species].set(cell)}
                            return factors(family,points,meta,changed)*jnp.asarray(free)
                        ad=np.asarray(jax.jit(jax.jacfwd(fn))(initial));checks=[]
                        for fraction in (5e-5,1.25e-5):
                            step=fraction*initial;shifted=[]
                            for sign in (-1,1):
                                requested=initial+sign*step
                                data=native(family,points,{'RFG-UseParametrization':0,'FermiMomentumTable':args.table,key:requested})
                                assert data[0]['resolved_controls']==meta['resolved_controls']
                                assert data[0]['table_name']==meta['table_name']
                                assert data[0]['table'][str(pdg)][species]==requested
                                shifted.append(np.array([r['value'] for r in data[1:]],dtype=float))
                            fd=(shifted[1]-shifted[0])/(2*step);error=float(np.max(np.abs(ad-fd)/np.maximum(np.abs(nominal),1e-25)))
                            assert error<2e-5,(family,key,fraction,error)
                            checks.append(dict(fraction=fraction,step=step,maximum_scaled_error=error))
                        saved['xml'].append(dict(family=family,key=key,checks=checks,nonzero_ad=int(np.count_nonzero(ad))))
                        atomic_json(progress,saved);jax.clear_caches();print(f'Nuclear RES XML {family} {key} passed',flush=True)
    atomic_json(out/'summary.json',dict(state='passed',source_hashes=source,native_identity_hash=native.identity_hash,table=args.table,pilots=saved['pilots'],xml=saved['xml'],xml_qualified=args.xml,
        scope='Only fixed-state nuclear multiplicity/Pauli applied to paired native elementary values; not independent elementary density requalification or nuclear convolution',full_P14_complete=False))


if __name__=='__main__':main()
