"""Explicit namespace map for the raw ordinary-MAID to RS fallback composition.

This bookkeeping does not promote the conditional branch or any derivative.
Availability-changing ordinary provider coordinates retain their exclusions.
"""
import jax.numpy as jnp
from genie_diff_scanner.models import maid_fallback as m,maid_xsec,res_rs_em,res_weak
from maid_density_profile import manifest as parent_manifest,resolved as parent_resolved


def manifest(meta):
    result=parent_manifest(meta)+[dict(key='fallback::'+key,kind='fallback',name=key,nominal=meta['fallback']['parameters'][key],disposition='regular_local') for key in res_rs_em.PARAMETERS]
    assert len(result)==441 and len({r['key'] for r in result})==441
    return result


def resolved(meta,item):
    return meta['fallback']['parameters'][item['name']] if item['kind']=='fallback' else parent_resolved(meta,item)


def function(meta,rows,native_rows,entries):
    """Return raw value vector in immutable row order with all inputs live."""
    fallback=meta['fallback'];constants=res_rs_em.Constants(**fallback['constants'],masses=tuple(r['mass'] for r in fallback['resonances']),widths=tuple(r['width'] for r in fallback['resonances']))
    counts=res_weak.normalization_counts(fallback['parameters'],constants)
    options=maid_xsec.Options(**meta['options'])
    # Batch each owning response branch; avoid repeating its traced algebra
    # for every kinematic row while preserving independent p/n namespaces.
    groups=[]
    for hit in (2212,2112):
        for probe in sorted({row[1] for row in rows if row[0]==hit}):
            for resonance in meta['resonances']:
                indices=[i for i,row in enumerate(rows) if row[:3]==[hit,probe,resonance]]
                if not indices:continue
                masses={native_rows[i]['lepton_mass'] for i in indices};assert len(masses)==1
                groups.append((hit,probe,resonance,indices,masses.pop()))
    def evaluate(vector):
        p={key:jnp.asarray(value,dtype=vector.dtype) for key,value in meta['parameters'].items()}
        fp={key:jnp.asarray(value,dtype=vector.dtype) for key,value in fallback['parameters'].items()}
        res={name:jnp.asarray(item['parameters'],dtype=vector.dtype) for name,item in meta['resonances'].items()}
        hp={side:{key:jnp.asarray(value,dtype=vector.dtype) for key,value in meta[side]['parameters'].items()} for side in ('proton','neutron')}
        fits={side:{name:jnp.asarray(item['coefficients'],dtype=vector.dtype) for name,item in meta[side]['fits'].items()} for side in ('proton','neutron')}
        for item,value in zip(entries,vector):
            kind=item['kind']
            if kind=='fallback':fp[item['name']]=value
            elif kind=='model':p[item['name']]=value
            elif kind=='resonance':res[item['resonance']]=res[item['resonance']].at[item['index']].set(value)
            elif kind=='provider':hp[item['side']][item['name']]=value
            else:fits[item['side']][item['resonance']]=fits[item['side']][item['resonance']].at[item['row'],item['col']].set(value)
        values=jnp.zeros(len(rows),dtype=vector.dtype)
        for hit,probe,name,indices,ml in groups:
            side='proton' if hit==2212 else 'neutron';provider=meta[side];fit=provider['fits'].get(name);selected=meta['resonances'][name]
            e,w,q=(jnp.asarray([rows[i][axis] for i in indices],dtype=vector.dtype) for axis in (3,4,5))
            result=m.density(p,maid_xsec.ResonanceParameters(*res[name]),hp[side],fp,e,w,q,resonance=name,
                orbital=selected['orbital'],hit=hit,probe=probe,lepton_mass=ml,constants=constants,options=options,counts=counts,fallback_options=res_rs_em.Options(**fallback['options']),
                coefficients=fits[side].get(name),has=(True,True,True) if fit is None else tuple(fit['has']),
                apply_width_scale=provider['apply_width_scale'],apply_p33_width_scale=provider['apply_p33_width_scale'],selected=selected['selected'])
            values=values.at[jnp.asarray(indices)].set(result.value)
        return values
    return evaluate
