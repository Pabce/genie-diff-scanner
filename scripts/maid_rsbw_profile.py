"""Resolved MAID RSOriginal-BW XML coordinates, development-only pure mapping.

The response uses its actual MAID or RS helicity provider. The line shape adds
three native BWNorm/cap controls; the BaryonResUtils pole masses remain literal
inputs distinct from XML MAID resonance masses. No cache history is inferred.
"""
import jax.numpy as jnp
from genie_diff_scanner.models import maid_rsbw as m,maid_xsec as point,res_em,res_weak
from maid_density_profile import manifest as ordinary_manifest,resolved as ordinary_resolved
from maid_rs_density_profile import manifest as rs_manifest,resolved as rs_resolved


def consumer_metadata(meta):
    """Adapt only provider export shape; no numeric value is substituted."""
    is_rs=meta['proton']['amplitude_source']!='MAID2007'
    assert is_rs==(meta['neutron']['amplitude_source']!='MAID2007')
    if not is_rs:return meta,False
    return meta|{side:meta[side]|{'parameters':meta[side]['rs_parameters']} for side in ('proton','neutron')},True


def manifest(meta):
    adapted,is_rs=consumer_metadata(meta)
    entries=(rs_manifest if is_rs else ordinary_manifest)(adapted)
    entries += [dict(key='model::'+key,kind='width_control',name=key,nominal=meta['width_parameters'][key],disposition='regular_local') for key in m.WIDTH_KEYS]
    assert len(entries)==(95 if is_rs else 431) and len({v['key'] for v in entries})==len(entries)
    return entries


def resolved(meta,item):
    if item['kind']=='width_control':return meta['width_parameters'][item['name']]
    adapted,is_rs=consumer_metadata(meta)
    return (rs_resolved if is_rs else ordinary_resolved)(adapted,item)


def line_inputs(meta):
    c=res_weak.Constants(proton_mass=meta['proton_mass'],neutron_mass=meta['neutron_mass'],neutral_pion_mass=meta['neutral_pion_mass'])
    masses=list(c.masses);widths=list(c.widths)
    for name,item in meta['resonances'].items():
        index=res_em.NAMES.index(name);masses[index]=item['pole_mass'];widths[index]=item['pole_width']
    c=c._replace(masses=tuple(masses),widths=tuple(widths))
    return c,res_weak.normalization_counts(meta['width_parameters'],c)


def function(meta,rows,native_rows,entries):
    """All represented controls live; the nominal Simpson count cell is static."""
    adapted,is_rs=consumer_metadata(meta);line_constants,counts=line_inputs(meta)
    c=point.Constants(*(meta[k] for k in ('alpha','proton_mass','neutron_mass','photon_test','small_number','q2_min')))
    options=point.Options(**meta['options']);groups=[]
    for hit in (2212,2112):
        for probe in sorted({row[1] for row in rows if row[0]==hit}):
            for name in meta['resonances']:
                indices=[i for i,row in enumerate(rows) if row[:3]==[hit,probe,name]]
                if not indices:continue
                masses={native_rows[i]['lepton_mass'] for i in indices};assert len(masses)==1
                groups.append((hit,probe,name,indices,masses.pop()))
    def evaluate(vector):
        p={key:jnp.asarray(value,dtype=vector.dtype) for key,value in meta['parameters'].items()}
        wp={key:jnp.asarray(value,dtype=vector.dtype) for key,value in meta['width_parameters'].items()}
        res={name:jnp.asarray(item['parameters'],dtype=vector.dtype) for name,item in meta['resonances'].items()}
        hp={side:{key:jnp.asarray(value,dtype=vector.dtype) for key,value in adapted[side]['parameters'].items()} for side in ('proton','neutron')}
        fits={side:{name:jnp.asarray(item['coefficients'],dtype=vector.dtype) for name,item in meta[side]['fits'].items()} for side in ('proton','neutron')}
        for item,value in zip(entries,vector):
            kind=item['kind']
            if kind=='model':p[item['name']]=value
            elif kind=='width_control':wp[item['name']]=value
            elif kind=='resonance':res[item['resonance']]=res[item['resonance']].at[item['index']].set(value)
            elif kind=='provider':hp[item['side']][item['name']]=value
            elif kind=='fit':fits[item['side']][item['resonance']]=fits[item['side']][item['resonance']].at[item['row'],item['col']].set(value)
            else:raise ValueError('Unknown RS BW coordinate kind')
        values=jnp.zeros(len(rows),dtype=vector.dtype)
        for hit,probe,name,indices,ml in groups:
            side='proton' if hit==2212 else 'neutron';provider=meta[side];item=meta['resonances'][name];fit=provider['fits'].get(name)
            e,w,q=(jnp.asarray([rows[i][axis] for i in indices],dtype=vector.dtype) for axis in (3,4,5))
            kwargs=dict(resonance=name,orbital=item['orbital'],hit=hit,probe=probe,lepton_mass=ml,constants=c,line_constants=line_constants,count=counts[res_em.NAMES.index(name)],options=options,selected=item['selected'])
            if is_rs:kwargs.update(rs_source=provider['amplitude_source'],pole_mass=item['pole_mass'],q_convention=provider['q_convention'])
            else:kwargs.update(coefficients=None if fit is None else fits[side][name],has=(True,True,True) if fit is None else tuple(fit['has']),apply_width_scale=provider['apply_width_scale'],apply_p33_width_scale=provider['apply_p33_width_scale'])
            result=m.density(p,point.ResonanceParameters(*res[name]),hp[side],wp,e,w,q,**kwargs)
            values=values.at[jnp.asarray(indices)].set(result.value)
        return values
    return evaluate
