"""Bounded owning-native MAID UseRSFallback composition values, no XML promotion."""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_fallback as m,maid_xsec,res_rs_em,res_weak
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
SOURCES=('src/genie_diff_scanner/models/maid_fallback.py','src/genie_diff_scanner/models/maid_xsec.py','src/genie_diff_scanner/models/maid_helicity.py','src/genie_diff_scanner/models/res_rs_em.py','src/genie_diff_scanner/models/res_em.py','src/genie_diff_scanner/models/res_weak.py','scripts/validate_maid_fallback.py')


def inputs(meta):
    f=meta['fallback'];c=res_rs_em.Constants(**f['constants'],masses=tuple(r['mass'] for r in f['resonances']),widths=tuple(r['width'] for r in f['resonances']))
    for key in maid_xsec.Constants._fields:assert getattr(c,key)==meta[key]
    assert f['algorithm']=='genie::ReinSehgalRESPXSec' and f['profile']=='EM-NoPauliBlock'
    assert f['proton_provider']=='genie::RSHelicityAmplModelEMp/Default' and f['neutron_provider']=='genie::RSHelicityAmplModelEMn/Default'
    return c,res_weak.normalization_counts(f['parameters'],c)


def evaluate_group(meta,rows,native_rows,indices):
    c,counts=inputs(meta);hit,probe,name=rows[indices[0]][:3];side='proton' if hit==2212 else 'neutron'
    h=meta[side];fit=h['fits'].get(name);r=meta['resonances'][name];ml={native_rows[i]['lepton_mass'] for i in indices};assert len(ml)==1
    e,w,q=(jnp.asarray([rows[i][k] for i in indices]) for k in (3,4,5))
    return m.density(meta['parameters'],maid_xsec.ResonanceParameters(*r['parameters']),h['parameters'],meta['fallback']['parameters'],e,w,q,
        resonance=name,orbital=r['orbital'],hit=hit,probe=probe,lepton_mass=ml.pop(),counts=counts,constants=c,options=maid_xsec.Options(**meta['options']),
        fallback_options=res_rs_em.Options(**meta['fallback']['options']),coefficients=None if fit is None else jnp.asarray(fit['coefficients']),
        has=(True,True,True) if fit is None else tuple(fit['has']),apply_width_scale=h['apply_width_scale'],apply_p33_width_scale=h['apply_p33_width_scale'],selected=r['selected'])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    owning=GENIE/'src/Physics/Resonance/XSection';paths=[owning/name for name in ('MAIDRESPXSec.cxx','MAIDRESPXSec.h','MAIDHelicityAmplModelEMp.cxx','MAIDHelicityAmplModelEMn.cxx','ReinSehgalRESPXSec.cxx','ReinSehgalRESPXSec.h','RSHelicityAmplModelEMp.cxx','RSHelicityAmplModelEMn.cxx')]+[GENIE/'src/Framework/ParticleData/BaryonResUtils.cxx',GENIE/'src/Framework/Utils/BWFunc.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',ROOT/'reference/maid_fallback.cxx',ROOT/'out/reference/maid-fallback-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/maid_fallback',paths,genie=GENIE,tune='G21_11m_00_000',native_profile='MAID_UseRSFallback_free_current_state_fresh_RS_normalization')
    rows=[[hit,probe,name,12. if abs(probe)==15 else 4.,w,.2] for hit in (2212,2112) for probe in (11,-11,13,-13,15,-15) for name in ('P33(1232)','S11(1535)','F35(1905)','F37(1950)') for w in (1.5,1.9,2.3)]
    rows += [[hit,probe,'F35(1905)',e,w,q] for hit in (2212,2112) for probe in (11,-11,13,-13,15,-15) for e,w,q in ((.1,1.9,.2),(4.,1.9,.001),(4.,1.9,0.))]
    configs=[('nominal',{}),('parent-scale',{'model::RES-EM-XSecScale':2.}),('child-scale',{'fallback::RES-EM-XSecScale':3.}),('parent-cut',{'model::Wcut':1.7}),('child-cut',{'fallback::Wcut':1.7})]
    sources={p:sha(ROOT/p) for p in SOURCES};signature=digest(dict(sources=sources,native=native.identity_hash,rows=rows,configs=configs));path=out/'progress.json';saved=json.loads(path.read_text()) if path.exists() else dict(signature=signature,records=[]);assert saved['signature']==signature
    for label,overrides in configs:
        if any(r['label']==label for r in saved['records']):continue
        with heavy('MAID fallback owning native '+label):data=native('UseRSFallback',rows,overrides)
        meta=data[0];inputs(meta);values=np.zeros(len(rows));flags=np.zeros(len(rows),dtype=bool)
        for namespace,keyvalue in [(k.split('::',1),v) for k,v in overrides.items()]:
            space,key=namespace;assert (meta if space=='model' else meta[space])['parameters'][key]==keyvalue
        partial=out/(label+'-groups.json');groups=json.loads(partial.read_text()) if partial.exists() else dict(signature=signature,groups=[]);assert groups['signature']==signature
        for hit in (2212,2112):
            for probe in (11,-11,13,-13,15,-15):
                tag=f'{hit}:{probe}';prior=next((g for g in groups['groups'] if g['group']==tag),None)
                if prior is None:
                    indices=[];v=[];f=[]
                    with heavy('MAID fallback pure '+label+' '+tag):
                        for name in ('P33(1232)','S11(1535)','F35(1905)','F37(1950)'):
                            ix=[i for i,row in enumerate(rows) if row[:3]==[hit,probe,name]];result=evaluate_group(meta,rows,data[1:],ix)
                            assert np.all(np.asarray(result.value_status)<=1),(label,tag,name,np.asarray(result.value_status))
                            indices+=ix;v+=np.asarray(result.value).tolist();f+=np.asarray(result.used_fallback).tolist()
                        prior=dict(group=tag,indices=indices,values=v,used_fallback=f)
                    groups['groups'].append(prior);atomic_json(partial,groups);print('MAID fallback pure group saved',label,tag,flush=True)
                values[prior['indices']]=prior['values'];flags[prior['indices']]=prior['used_fallback']
        expected=np.asarray([r['value'] for r in data[1:]]);scale=np.maximum(abs(expected),max(np.max(abs(expected))*1e-10,1e-18));error=float(np.max(abs(values-expected)/scale));assert error<3e-11,(label,error)
        for i,r in enumerate(data[1:]):
            assert r['actual_a']==1 and r['actual_z']==int(r['hit']==2212) and r['assume_free'] and r['valid_process']
            intended=r['valid_kinematics'] and rows[i][5]>0 and (not meta['options']['use_join'] or rows[i][4]<meta['parameters']['Wcut']) and not r['provider_valid']
            assert flags[i]==intended,(label,i,flags[i],intended)
            if flags[i]:assert r['value']==r['fallback_value'],(label,i)
        record=dict(label=label,overrides=overrides,points=len(rows),fallback_rows=int(flags.sum()),scaled_value=error);saved['records'].append(record);atomic_json(path,saved);atomic_json(out/(label+'-fixture.json'),dict(rows=rows,native=data));print('MAID fallback configuration saved',record,flush=True)
    atomic_json(out/'summary.json',dict(state='passed_bounded_named_fallback_composition_values_only',source_hashes=sources,native_identity_hash=native.identity_hash,configurations=len(configs),points=len(configs)*len(rows),records=saved['records'],XML_derivatives_qualified=False,scope='UseRSFallback ordinary providers, MAIDW2 no native parent cap, free p/n all charged flavors/signs; fresh child BWNorm; no nuclear or integral claim'))
if __name__=='__main__':main()
