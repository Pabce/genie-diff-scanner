#!/usr/bin/env python3
"""Pure stationary RES densities against immutable native nuclear fixtures.

This first bounded comparison reuses verified native paired-state output; its
prediction uses only pure elementary kernels and the explicit nuclear table.
Each static channel group is checkpointed and releases the shared heavy lock.
"""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_nuclear as n,res_nuclear_xsec as full,res_weak as rs,res_mk as mk
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import sha,digest
from res_mk_validation_lock import heavy

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/weak-res'
INPUTS={'RS':BASE/'rs-qualified-v1/pilot-values.json',
        'BSKLN':BASE/'bskln-pilot-v2/BRS-pilot.json',
        'MK':BASE/'mk-angular-xml-v1/native-fixture.json'}


def sources():
    names=('res_nuclear_xsec','res_nuclear','nuclear_general','res_weak','res_bskln',
           'res_weak_helicity','res_em','res_mk','res_mk_background','res_mk_resonance',
           'free_weak','qel_form_factors','elastic_form_factors')
    paths=[ROOT/'src/genie_diff_scanner/models'/(name+'.py') for name in names]
    paths += [Path(__file__),ROOT/'src/genie_diff_scanner/numerics/cubic.py']
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def resolved(family,meta):
    """Match the named WithPauliBlock consumer to its pure elementary inputs."""
    template=json.loads(INPUTS[family].read_text());p=template['parameters']
    original=template['native'][0] if family=='MK' else template['meta']
    # The XML profiles differ only by XSec-Integrator. Nuclear controls and the
    # table are explicitly supplied here. All remaining parent registry reads
    # must agree, including child algorithm identities and discrete switches.
    excluded={'XSec-Integrator','FermiMomentumTable','RFG-UseParametrization'}
    for key,value in original['registry'].items():
        if key not in excluded:assert meta['registry'][key]==value,(family,key)
    constants=dict(template['constants'])
    for key in ('masses','widths'):constants[key]=tuple(constants[key])
    c=mk.Constants(**constants) if family=='MK' else rs.Constants(**constants)
    assert c.proton_mass==meta['masses']['2212'] and c.neutron_mass==meta['masses']['2112']
    if family=='MK':assert c.pion_mass==(meta['masses']['111']+meta['masses']['211']+meta['masses']['-211'])/3
    return template,p,c


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();pilot=args.pilot.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    summary=json.loads((pilot/'summary.json').read_text());assert summary['state']=='passed'
    inputs={str(p.relative_to(ROOT)):sha(p) for p in INPUTS.values()}
    for family in INPUTS:inputs[str((pilot/(family+'-table-fixture.json')).relative_to(ROOT))]=sha(pilot/(family+'-table-fixture.json'))
    source=sources();signature=digest(dict(sources=source,inputs=inputs,native=summary['native_identity_hash']))
    progress=out/'progress.json';saved=json.loads(progress.read_text()) if progress.exists() else dict(signature=signature,groups=[])
    assert saved['signature']==signature,'Preserve evidence and select a new directory after a source change'
    completed={g['key'] for g in saved['groups']}
    for family in INPUTS:
        fixture=json.loads((pilot/(family+'-table-fixture.json')).read_text());meta=fixture['native'][0]
        template,p,c=resolved(family,meta);table={int(k):jnp.asarray(v) for k,v in meta['table'].items()}
        assert meta['resolved_controls']['UsePauliBlockingForRES'] and not meta['resolved_controls']['RFG-UseParametrization']
        groups={}
        # Three targets exercise e, mu and tau with both signs and hit species;
        # C13 also exercises exact native nearest-Z table resolution.
        for row,native in zip(fixture['rows'],fixture['native'][1:]):
            if (row[0],row[1]) not in ((12,6),(40,18),(13,6)):continue
            a,z,hit,probe,current,index,e,w,q,ct,phi,dim,skip=row
            key=(family,a,z,hit,probe,current,index,dim)
            groups.setdefault(key,[]).append((row,native))
        for selectors,items in groups.items():
            key=':'.join(map(str,selectors))
            if key in completed:continue
            _,a,z,hit,probe,cc,index,dim=selectors;current='NC' if cc else 'CC'
            spec=n.NuclearSpec(family,a,z,hit,'WQ2ctp' if dim==3 else 'WQ2ctpphi' if dim==4 else 'WQ2')
            matrix=np.asarray([row[6:11] for row,_ in items],dtype=float)
            e,w,q,ct,phi=(jnp.asarray(matrix[:,i]) for i in range(5))
            parameters={k:jnp.asarray(v) for k,v in p[current].items()}
            def predict(pars,t):
                if family=='MK':
                    return full.mk_density(pars,e,w,q,ct,spec=spec,channel=index,probe=probe,
                         branching=tuple(template['branching']),constants=c,phi=phi if dim==4 else None,table=t)
                fn=full.rs_density if family=='RS' else full.bskln_density
                extra={'tau_table':template['tau_tables'].get(str(probe))} if family=='RS' else {}
                return fn(pars,e,w,q,spec=spec,current=current,probe=probe,hit=hit,resonance=index,
                          counts=tuple(template['counts']),constants=c,table=t,
                          charged_pion_mass=meta['charged_pion_constant'],**extra)
            reference=np.asarray([record['value'] for _,record in items]);free=np.asarray([record['free_value'] for _,record in items])
            with heavy('pure nuclear RES '+key):
                value=np.asarray(jax.jit(predict)(parameters,table))
                error=float(np.max(np.abs(value-reference)/np.maximum(np.abs(reference),1e-25)))
                record=dict(key=key,rows=[row for row,_ in items],native=reference.tolist(),native_free=free.tolist(),
                            pure=value.tolist(),maximum_relative_error=error)
                atomic_json(out/'latest-group.json',record)
                np.testing.assert_allclose(value,reference,rtol=2e-9,atol=1e-27)
                saved['groups'].append(record);atomic_json(progress,saved);jax.clear_caches()
                print(f'Pure nuclear RES {key}: {len(items)} states passed, relative {error:.3g}',flush=True)
    atomic_json(out/'summary.json',dict(state='passed',sources=source,inputs=inputs,native_identity_hash=summary['native_identity_hash'],
       groups=len(saved['groups']),points=sum(len(g['rows']) for g in saved['groups']),
       maximum_relative_error=max(g['maximum_relative_error'] for g in saved['groups']),
       scope='Value-only stationary on-shell nuclear RS/BRS/MK densities, explicit SuSA table, C12/Ar40/C13 and all6 signs/flavors. Pure elementary prediction, not native-free multiplied prediction. No convolution, nuclear integral or child XML derivative promotion.'))


if __name__=='__main__':main()
