"""Explicit development MAID consumer-coordinate map; no native calls.

Owning source: MAIDRESPXSec::LoadConfig/LoadMAID2007ResParam and the actual
exported provider registry. Optional per-resonance controls remain represented.
"""
import jax.numpy as jnp
from genie_diff_scanner.models import maid_xsec as m,maid_nuclear as nuclear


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
        prefix='MAID2008' if not provider['neutron'] and provider['amplitude_source']=='MAID2008' else 'MAID2007'
        for res,fit in provider['fits'].items():
            dependent=res=='P11(1440)' or any(flag and any(value!=0 for value in coefficients[1:])
                for flag,coefficients in zip(fit['has'],fit['coefficients']))
            for row,amp in enumerate(('A12','A32','S12')):
                if res=='P11(1440)' and row==1:continue
                suffixes=('A0','C1','C2','C4','Beta') if res=='P11(1440)' else ('A0','Alpha','A2','A4','Beta')
                for col,suffix in enumerate(suffixes):
                    generic=amp+'@'+res+'-'+suffix
                    key=generic if generic in provider['registry'] else prefix+'-'+generic
                    disposition='regular_local'
                    if not dependent and fit['has'][row] and col>0:
                        disposition='unqualified_virtual_provider_availability_boundary'
                    entries.append(dict(key=side+'::'+key,kind='fit',side=side,resonance=res,row=row,col=col,
                        nominal=fit['coefficients'][row][col],disposition=disposition))
    assert len({item['key'] for item in entries})==len(entries)==428
    return entries


def resolved(meta,item):
    kind=item['kind']
    if kind=='model':return meta['parameters'][item['name']]
    if kind=='resonance':return meta['resonances'][item['resonance']]['parameters'][item['index']]
    if kind=='provider':return meta[item['side']]['parameters'][item['name']]
    return meta[item['side']]['fits'][item['resonance']]['coefficients'][item['row']][item['col']]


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
            e,w,q=(jnp.asarray([rows[i][axis] for i in indices],dtype=vector.dtype) for axis in (3,4,5))
            result=nuclear.density(p,m.ResonanceParameters(*res[name]),hp[side],e,w,q,target=target,resonance=name,
                orbital=selected['orbital'],hit=hit,probe=probe,lepton_mass=ml,constants=constants,options=options,
                coefficients=fits[side].get(name),has=(True,True,True) if fit is None else tuple(fit['has']),
                apply_width_scale=provider['apply_width_scale'],apply_p33_width_scale=provider['apply_p33_width_scale'],selected=selected['selected'])
            values=values.at[jnp.asarray(indices)].set(result.value)
        return values
    return evaluate
