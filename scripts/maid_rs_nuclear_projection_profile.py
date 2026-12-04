"""Explicit stationary nuclear MAID RS outgoing-projection XML map; no native calls.

Owning source: MAIDRESPXSec::LoadConfig/LoadMAID2007ResParam and the actual
exported provider registry. Optional per-resonance controls remain represented.
"""
import jax.numpy as jnp
from genie_diff_scanner.models import maid_rs_xsec as m,maid_nuclear_projection as projection


def manifest(meta):
    entries=[dict(key='model::'+key,kind='model',name=key,nominal=value,disposition='regular_local')
             for key,value in meta['parameters'].items()]
    names=('Mass','Width','PiBR','TwoPiBR','EtaBR','Xr')
    fallback={0:'DeltaMass',1:'DeltaWidth',5:'DeltaXr'}
    for res,item in meta['resonances'].items():
        for index,(name,value) in enumerate(zip(names,item['parameters'])):
            key=name+'@'+res
            if res=='P33(1232)' and index in fallback and key not in meta['registry']:
                key=fallback[index]
            disposition='regular_local'
            opts=meta['options']
            # Native positive branching guards can give different one-sided
            # derivatives at zero. Do not promote an AD choice at that tie.
            if value==0 and ((index==2 and (opts['pion_numerator'] or opts['total_width']=='FullMAID'))
                or (index==3 and opts['total_width']=='FullMAID' and opts['use_two_pion'])
                or (index==4 and opts['total_width']=='FullMAID' and opts['use_eta'])):
                disposition='unqualified_zero_partial_width_branch'
            entries.append(dict(key='model::'+key,kind='resonance',resonance=res,index=index,
                                nominal=value,disposition=disposition))
    for side in ('proton','neutron'):
        provider=meta[side]
        for key,value in provider['parameters'].items():
            entries.append(dict(key=side+'::'+key,kind='provider',side=side,name=key,nominal=value,disposition='regular_local'))
    assert len({item['key'] for item in entries})==len(entries)==92
    return entries


def resolved(meta,item):
    kind=item['kind']
    if kind=='model':return meta['parameters'][item['name']]
    if kind=='resonance':return meta['resonances'][item['resonance']]['parameters'][item['index']]
    if kind=='provider':return meta[item['side']]['parameters'][item['name']]
    raise ValueError('Unknown RS density coordinate kind')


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
        for item,value in zip(entries,vector):
            kind=item['kind']
            if kind=='model':p[item['name']]=value
            elif kind=='resonance':res[item['resonance']]=res[item['resonance']].at[item['index']].set(value)
            elif kind=='provider':hp[item['side']][item['name']]=value
            else:raise ValueError('Unknown RS density coordinate kind')
        values=jnp.zeros(len(rows),dtype=vector.dtype)
        for hit,probe,name,indices,ml in groups:
            side='proton' if hit==2212 else 'neutron';provider=meta[side];selected=meta['resonances'][name]
            e=jnp.asarray([rows[i][3] for i in indices],dtype=vector.dtype)
            ep,cosine=(jnp.asarray([native_rows[i][key] for i in indices],dtype=vector.dtype) for key in ('eprime','cosine'))
            incident={native_rows[i]['incident_mass'] for i in indices};assert len(incident)==1
            result=projection.outgoing_density(p,m.ResonanceParameters(*res[name]),hp[side],e,ep,cosine,target=target,resonance=name,
                orbital=selected['orbital'],hit=hit,probe=probe,incident_mass=incident.pop(),final_mass=ml,constants=constants,options=options,
                rs_source=provider['amplitude_source'],pole_mass=selected['pole_mass'],q_convention=provider['q_convention'],selected=selected['selected'])
            values=values.at[jnp.asarray(indices)].set(result.value)
        return values
    return evaluate
