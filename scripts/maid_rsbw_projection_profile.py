"""All live RSBW XML controls at fixed physical outgoing coordinates.

Only the physical map is changed from the sealed point-vector construction.
The physical masses and selected Eprime/cosine are explicit non-XML inputs.
"""
import jax.numpy as jnp
from genie_diff_scanner.models import maid_rsbw_projection as m,maid_xsec as point,res_em
from maid_rsbw_profile import consumer_metadata,manifest,resolved,line_inputs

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
                incident={native_rows[i]['incident_mass'] for i in indices};assert len(incident)==1
                groups.append((hit,probe,name,indices,masses.pop(),incident.pop()))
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
        for hit,probe,name,indices,ml,mi in groups:
            side='proton' if hit==2212 else 'neutron';provider=meta[side];item=meta['resonances'][name];fit=provider['fits'].get(name)
            e=jnp.asarray([rows[i][3] for i in indices],dtype=vector.dtype)
            ep,cos=(jnp.asarray([native_rows[i][key] for i in indices],dtype=vector.dtype) for key in ('eprime','cosine'))
            kwargs=dict(resonance=name,orbital=item['orbital'],hit=hit,probe=probe,incident_mass=mi,final_mass=ml,constants=c,line_constants=line_constants,count=counts[res_em.NAMES.index(name)],options=options,selected=item['selected'])
            if is_rs:kwargs.update(rs_source=provider['amplitude_source'],pole_mass=item['pole_mass'],q_convention=provider['q_convention'])
            else:kwargs.update(coefficients=None if fit is None else fits[side][name],has=(True,True,True) if fit is None else tuple(fit['has']),apply_width_scale=provider['apply_width_scale'],apply_p33_width_scale=provider['apply_p33_width_scale'])
            result=m.outgoing_density(p,point.ResonanceParameters(*res[name]),hp[side],wp,e,ep,cos,**kwargs)
            values=values.at[jnp.asarray(indices)].set(result.value)
        return values
    return evaluate
