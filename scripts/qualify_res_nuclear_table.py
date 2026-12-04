#!/usr/bin/env python3
"""All live table-cell derivatives of the fixed-state nuclear RES multiplier.

The bounded pilot must pass first. Small native configurations are grouped into
short compute quanta, with immutable-vector cache receipts and a checkpoint per
coordinate. This verifies table derivatives only; elementary model parameters
and nuclear distributions are outside this multiplier slice.
"""
import argparse,json,shutil,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from validate_res_nuclear import ROOT,GENIE,source_closure,factors
from res_mk_validation_lock import heavy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=6)
    args=parser.parse_args();pilot=args.pilot.resolve();out=args.output.resolve()
    if not 1<=args.batch_size<=12:raise ValueError('Compute batch size must be in1..12')
    summary=json.loads((pilot/'summary.json').read_text());assert summary['state']=='passed'
    for name,h in summary['source_hashes'].items():assert sha(ROOT/name)==h,name
    out.mkdir(parents=True,exist_ok=True)
    native=DirectCampaign(out,ROOT/'out/reference/res_nuclear',source_closure(),genie=GENIE,
        native_profile='WithPauliBlock_fixed_stationary_on_shell_native_density_paired_assume_free_no_skip')
    assert summary['native_identity_hash']==native.identity_hash
    source={**summary['source_hashes'],str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    fixtures={family:json.loads((pilot/(family+'-table-fixture.json')).read_text()) for family in ('RS','BSKLN','MK')}
    signature=digest(dict(native=native.identity_hash,source=source,fixtures={f:sha(pilot/(f+'-table-fixture.json')) for f in fixtures},fractions=[5e-5,1.25e-5],gate=2e-5))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,checks=[])
    assert saved['signature']==signature
    for family,fixture in fixtures.items():
        points=fixture['rows'];meta=fixture['native'][0]
        assert meta['table_name']==summary['table'] and meta['resolved_controls']['RFG-UseParametrization'] is False
        assert meta['resolved_controls']['UsePauliBlockingForRES'] is True and meta['table_fallback_allowed'] is False
        table={int(k):jnp.asarray(v) for k,v in meta['table'].items()}
        nominal=np.asarray([r['value'] for r in fixture['native'][1:]],dtype=float)
        free=np.asarray([r['free_value'] for r in fixture['native'][1:]],dtype=float)
        keys=[(pdg,species) for pdg in sorted(table) for species in (0,1)]
        for start in range(0,len(keys),args.batch_size):
            batch=keys[start:start+args.batch_size]
            completed={(c['family'],c['pdg'],c['species']) for c in saved['checks']}
            if all((family,pdg,species) in completed for pdg,species in batch):continue
            with heavy(f'nuclear RES {family} table XML {start+1}..{min(start+len(batch),len(keys))}'):
                for pdg,species in batch:
                    if (family,pdg,species) in completed:continue
                    initial=float(table[pdg][species]);key=f'KF@{pdg}:'+('p' if species==0 else 'n')
                    def fn(cell):
                        changed={**table,pdg:table[pdg].at[species].set(cell)}
                        return factors(family,points,meta,changed)*jnp.asarray(free)
                    ad=np.asarray(jax.jit(jax.jacfwd(fn))(initial));steps=[]
                    for fraction in (5e-5,1.25e-5):
                        step=fraction*initial;values=[]
                        for sign in (-1,1):
                            requested=initial+sign*step
                            output=native(family,points,{'RFG-UseParametrization':0,'FermiMomentumTable':meta['table_name'],key:requested})
                            header=output[0]
                            assert header['resolved_controls']==meta['resolved_controls'] and header['table_name']==meta['table_name']
                            assert header['table'][str(pdg)][species]==requested
                            values.append(np.asarray([r['value'] for r in output[1:]],dtype=float))
                        fd=(values[1]-values[0])/(2*step)
                        error=float(np.max(np.abs(fd-ad)/np.maximum(np.abs(nominal),1e-25)))
                        assert np.isfinite(error) and error<2e-5,(family,key,step,error)
                        steps.append(dict(step=step,fraction=fraction,maximum_scaled_error=error))
                    saved['checks'].append(dict(family=family,pdg=pdg,species=species,key=key,steps=steps,nonzero_ad_count=int(np.count_nonzero(ad))))
                    atomic_json(checkpoint,saved);jax.clear_caches()
                    print(f'Nuclear RES {family} {key}: both native FD steps passed',flush=True)
    atomic_json(out/'summary.json',dict(state='passed',source_hashes=source,native_identity_hash=native.identity_hash,table=summary['table'],checks=saved['checks'],
        coordinates_per_family=len(fixtures['RS']['native'][0]['table'])*2,
        maximum_scaled_fd_error=max(s['maximum_scaled_error'] for c in saved['checks'] for s in c['steps']),
        scope='Fixed stationary-state multiplicity/Pauli table-cell derivatives against independent paired native values. All selected table entries are exposed; zero local columns are recorded explicitly. No elementary parameter, full nuclear density/integral or convolution qualification.',full_P14_complete=False))


if __name__=='__main__':main()
