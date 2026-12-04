"""Bounded stationary nuclear MAID values and native species-count bridge."""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_nuclear as m,maid_xsec,res_rs_em,res_weak
from genie_diff_scanner.core.contracts import Target
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
SOURCES=('src/genie_diff_scanner/models/maid_nuclear.py','src/genie_diff_scanner/models/maid_fallback.py','src/genie_diff_scanner/models/maid_xsec.py','src/genie_diff_scanner/models/maid_helicity.py','src/genie_diff_scanner/models/res_rs_em.py','src/genie_diff_scanner/models/res_em.py','src/genie_diff_scanner/models/res_weak.py','scripts/validate_maid_nuclear.py')


def evaluate(meta,rows,native,ix):
    ion,hit,probe,name=rows[ix[0]][:4];target=Target(ion,(ion//10)%1000,(ion//10000)%1000)
    side='proton' if hit==2212 else 'neutron';h=meta[side];fit=h['fits'].get(name);r=meta['resonances'][name]
    masses={native[i]['lepton_mass'] for i in ix};assert len(masses)==1
    e,w,q=(jnp.asarray([rows[i][k] for i in ix]) for k in (4,5,6))
    kwargs=dict(target=target,resonance=name,orbital=r['orbital'],hit=hit,probe=probe,lepton_mass=masses.pop(),options=maid_xsec.Options(**meta['options']),coefficients=None if fit is None else jnp.asarray(fit['coefficients']),has=(True,True,True) if fit is None else tuple(fit['has']),apply_width_scale=h['apply_width_scale'],apply_p33_width_scale=h['apply_p33_width_scale'],selected=r['selected'])
    res=maid_xsec.ResonanceParameters(*r['parameters'])
    if meta['fallback_enabled']:
        f=meta['fallback'];c=res_rs_em.Constants(**f['constants'],masses=tuple(r['mass'] for r in f['resonances']),widths=tuple(r['width'] for r in f['resonances']))
        for key in maid_xsec.Constants._fields:assert getattr(c,key)==meta[key]
        assert not meta['fallback_pauli'] and f['algorithm']=='genie::ReinSehgalRESPXSec' and f['profile']=='EM-NoPauliBlock'
        return m.fallback_density(meta['parameters'],res,h['parameters'],f['parameters'],e,w,q,counts=res_weak.normalization_counts(f['parameters'],c),constants=c,fallback_options=res_rs_em.Options(**f['options']),**kwargs)
    assert meta['fallback'] is None
    return m.density(meta['parameters'],res,h['parameters'],e,w,q,constants=maid_xsec.Constants(**{k:meta[k] for k in maid_xsec.Constants._fields}),**kwargs)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    owning=GENIE/'src/Physics/Resonance/XSection';paths=[owning/name for name in ('MAIDRESPXSec.cxx','MAIDRESPXSec.h','MAIDHelicityAmplModelEMp.cxx','MAIDHelicityAmplModelEMn.cxx','ReinSehgalRESPXSec.cxx','ReinSehgalRESPXSec.h','RSHelicityAmplModelEMp.cxx','RSHelicityAmplModelEMn.cxx')]+[GENIE/'src/Framework/ParticleData/BaryonResUtils.cxx',GENIE/'src/Framework/Utils/BWFunc.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Interaction/Target.cxx',ROOT/'reference/maid_nuclear.cxx',ROOT/'out/reference/maid-nuclear-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/maid_nuclear',paths,genie=GENIE,tune='G21_11m_00_000',native_profile='MAID_stationary_physical_hit_nuclear_species_no_Pauli_fresh_RS_normalization')
    targets=(1000060120,1000180400,1000260560);names=('P33(1232)','S11(1535)','F35(1905)','F37(1950)')
    rows=[[ion,hit,probe,name,12. if abs(probe)==15 else 4.,w,.2] for ion in targets for hit in (2212,2112) for probe in (11,-11,13,-13,15,-15) for name in names for w in (1.5,1.9)]
    rows += [[ion,hit,probe,'F35(1905)',e,1.9,q] for ion in targets for hit in (2212,2112) for probe in (11,-11,13,-13,15,-15) for e,q in ((.1,.2),(4.,.001))]
    sources={p:sha(ROOT/p) for p in SOURCES};profiles=('Default','UseRSFallback');signature=digest(dict(sources=sources,native=native.identity_hash,rows=rows,profiles=profiles));path=out/'progress.json';saved=json.loads(path.read_text()) if path.exists() else dict(signature=signature,records=[]);assert saved['signature']==signature
    for profile in profiles:
        if any(r['profile']==profile for r in saved['records']):continue
        with heavy('Stationary nuclear MAID native '+profile):data=native(profile,rows)
        meta=data[0];assert meta['fallback_enabled']==(profile=='UseRSFallback');values=np.zeros(len(rows))
        partial=out/(profile+'-groups.json');groups=json.loads(partial.read_text()) if partial.exists() else dict(signature=signature,groups=[]);assert groups['signature']==signature
        for hit in (2212,2112):
            for probe in (11,-11,13,-13,15,-15):
                tag=f'{hit}:{probe}';prior=next((g for g in groups['groups'] if g['group']==tag),None)
                if prior is None:
                    indices=[];v=[]
                    with heavy('Stationary nuclear MAID pure '+profile+' '+tag):
                        for ion in targets:
                            for name in names:
                                ix=[i for i,row in enumerate(rows) if row[:4]==[ion,hit,probe,name]];result=evaluate(meta,rows,data[1:],ix);assert np.all(np.asarray(result.value_status)<=1),(profile,ion,tag,name,np.asarray(result.value_status));indices+=ix;v+=np.asarray(result.value).tolist()
                        prior=dict(group=tag,indices=indices,values=v)
                    groups['groups'].append(prior);atomic_json(partial,groups);print('Stationary nuclear MAID pure group saved',profile,tag,flush=True)
                values[prior['indices']]=prior['values']
        expected=np.asarray([r['value'] for r in data[1:]]);scale=np.maximum(abs(expected),max(np.max(abs(expected))*1e-10,1e-18));error=float(np.max(abs(values-expected)/scale));assert error<3e-11,(profile,error)
        for row,r in zip(rows,data[1:]):
            ion,hit=row[:2];a,z=(ion//10)%1000,(ion//10000)%1000;count=z if hit==2212 else a-z
            assert r['ion']==ion and r['actual_a']==a and r['actual_z']==z and not r['assume_free'] and r['valid_process']
            assert r['species_count']==count and r['hit_momentum']==0 and r['hit_energy']==r['mass']==meta['proton_mass' if hit==2212 else 'neutron_mass']
            assert r['value']==count*r['assume_free_value'],(profile,row,r['value'],count*r['assume_free_value'])
        record=dict(profile=profile,points=len(rows),scaled_value=error,positive_points=int(np.count_nonzero(expected>0)),native_count_bridge_bitexact=True);saved['records'].append(record);atomic_json(path,saved);atomic_json(out/(profile+'-fixture.json'),dict(rows=rows,native=data));print('Stationary nuclear MAID configuration saved',record,flush=True)
    atomic_json(out/'summary.json',dict(state='passed_bounded_stationary_nuclear_values_only',source_hashes=sources,native_identity_hash=native.identity_hash,profiles=len(profiles),points=len(rows)*len(profiles),records=saved['records'],XML_derivatives_qualified=False,scope='C12/Ar40/Fe56 stationary physical p/n hits, Default and UseRSFallback ordinary providers, MAIDW2 no native parent cap, all charged flavors/signs; no Pauli/binding/momentum fold/integral or general target qualification'))
if __name__=='__main__':main()
