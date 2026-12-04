"""Development-only live XML map for the stationary MAID projection proof."""
import jax.numpy as jnp
from genie_diff_scanner.models import maid_xsec as m,maid_nuclear_projection as projection

def function(meta,rows,native_rows,entries,*,target):
    """Return raw value vector in immutable row order with all inputs live."""
    constants=m.Constants(*(meta[k] for k in ('alpha','proton_mass','neutron_mass','photon_test','small_number','q2_min')))
    options=m.Options(**meta['options'])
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
        res={name:jnp.asarray(item['parameters'],dtype=vector.dtype) for name,item in meta['resonances'].items()}
        hp={side:{key:jnp.asarray(value,dtype=vector.dtype) for key,value in meta[side]['parameters'].items()} for side in ('proton','neutron')}
        fits={side:{name:jnp.asarray(item['coefficients'],dtype=vector.dtype) for name,item in meta[side]['fits'].items()} for side in ('proton','neutron')}
        for item,value in zip(entries,vector):
            kind=item['kind']
            if kind=='model':p[item['name']]=value
            elif kind=='resonance':res[item['resonance']]=res[item['resonance']].at[item['index']].set(value)
            elif kind=='provider':hp[item['side']][item['name']]=value
            else:fits[item['side']][item['resonance']]=fits[item['side']][item['resonance']].at[item['row'],item['col']].set(value)
        values=jnp.zeros(len(rows),dtype=vector.dtype)
        for hit,probe,name,indices,ml in groups:
            side='proton' if hit==2212 else 'neutron';provider=meta[side];fit=provider['fits'].get(name);selected=meta['resonances'][name]
            e=jnp.asarray([rows[i][3] for i in indices],dtype=vector.dtype)
            ep=jnp.asarray([native_rows[i]['eprime'] for i in indices],dtype=vector.dtype)
            cosine=jnp.asarray([native_rows[i]['cosine'] for i in indices],dtype=vector.dtype)
            incident={native_rows[i]['incident_mass'] for i in indices};assert len(incident)==1
            result=projection.outgoing_density(p,m.ResonanceParameters(*res[name]),hp[side],e,ep,cosine,target=target,resonance=name,
                orbital=selected['orbital'],hit=hit,probe=probe,incident_mass=incident.pop(),final_mass=ml,constants=constants,options=options,
                coefficients=fits[side].get(name),has=(True,True,True) if fit is None else tuple(fit['has']),
                apply_width_scale=provider['apply_width_scale'],apply_p33_width_scale=provider['apply_p33_width_scale'],selected=selected['selected'])
            values=values.at[jnp.asarray(indices)].set(result.value)
        return values
    return evaluate
