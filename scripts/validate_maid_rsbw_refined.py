"""Advertised MAID RSOriginal-BW owning values and three-width native FD pilot."""
import argparse,json,math
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_rsbw as m,maid_xsec as point,res_weak,res_em
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
PROFILES=('DirectAS-RSOriginalBW','DirectAS-RSOriginal-RSOriginalBW','DirectAS-RSOriginalP33-RSOriginalBW')


def function(meta,rows,native_rows):
    c=point.Constants(*(meta[k] for k in ('alpha','proton_mass','neutron_mass','photon_test','small_number','q2_min')))
    constants=res_weak.Constants(proton_mass=meta['proton_mass'],neutron_mass=meta['neutron_mass'],neutral_pion_mass=meta['neutral_pion_mass'])
    masses=list(constants.masses);widths=list(constants.widths)
    for name,item in meta['resonances'].items():
        i=res_em.NAMES.index(name);masses[i]=item['pole_mass'];widths[i]=item['pole_width']
    constants=constants._replace(masses=tuple(masses),widths=tuple(widths));counts=res_weak.normalization_counts(meta['width_parameters'],constants)
    p={k:jnp.asarray(v,dtype=jnp.float64) for k,v in meta['parameters'].items()};options=point.Options(**meta['options'])
    def evaluate(vector):
        wp=dict(zip(m.WIDTH_KEYS,vector));values=jnp.zeros((len(rows),2))
        for hit in (2212,2112):
            side='proton' if hit==2212 else 'neutron';hp=meta[side];is_rs=hp['amplitude_source']!='MAID2007'
            provider={k:jnp.asarray(v,dtype=jnp.float64) for k,v in hp['rs_parameters' if is_rs else 'parameters'].items()}
            for name,item in meta['resonances'].items():
                indices=[i for i,row in enumerate(rows) if row[0]==hit and row[2]==name]
                if not indices:continue
                res=point.ResonanceParameters(*map(jnp.asarray,item['parameters']));i=res_em.NAMES.index(name);fit=hp['fits'].get(name)
                e,w,q=(jnp.asarray([rows[k][j] for k in indices]) for j in (3,4,5));mls={native_rows[k]['lepton_mass'] for k in indices};assert len(mls)==1
                kwargs=dict(resonance=name,orbital=item['orbital'],hit=hit,probe=11,lepton_mass=mls.pop(),constants=c,line_constants=constants,count=counts[i],options=options,selected=item['selected'])
                if is_rs:kwargs.update(rs_source=hp['amplitude_source'],pole_mass=item['pole_mass'],q_convention=hp['q_convention'])
                else:kwargs.update(coefficients=None if fit is None else jnp.asarray(fit['coefficients'],dtype=jnp.float64),has=(True,True,True) if fit is None else tuple(fit['has']),apply_width_scale=hp['apply_width_scale'],apply_p33_width_scale=hp['apply_p33_width_scale'])
                result=m.density(p,res,provider,wp,e,w,q,**kwargs)
                line=m.line_shape(wp,w,res.mass,resonance=i,count=counts[i],constants=constants,correction=options.correction,apply_cap=False)
                values=values.at[jnp.asarray(indices),0].set(result.value);values=values.at[jnp.asarray(indices),1].set(line.value)
        return values
    return evaluate,constants,counts


def width_mesh_signature(meta,constants,counts):
    signature=[];mean=(constants.proton_mass+constants.neutron_mass)/2
    for name,item in meta['resonances'].items():
        index=res_em.NAMES.index(name);key=m.WIDTH_KEYS[item['index']]
        high=item['pole_mass']+meta['width_parameters'][key]*item['pole_width']
        for cut in (mean-constants.neutral_pion_mass,mean+constants.neutral_pion_mass):
            signature.append(math.floor((cut-.001)/(high-.001)*(counts[index]-1)))
    return signature


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    own=GENIE/'src/Physics/Resonance/XSection';paths=[own/f for f in ('MAIDRESPXSec.cxx','MAIDRESPXSec.h','MAIDHelicityAmplModelEMp.cxx','MAIDHelicityAmplModelEMp.h','MAIDHelicityAmplModelEMn.cxx','RSHelicityAmplModelEMp.cxx','RSHelicityAmplModelEMn.cxx')]+[GENIE/'src/Framework/ParticleData/BaryonResUtils.cxx',GENIE/'src/Framework/Utils/BWFunc.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Utils/KineUtils.cxx',ROOT/'reference/maid_rsbw.cxx',ROOT/'out/reference/maid-rsbw-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/maid_rsbw',paths,genie=GENIE,tune='G21_11m_00_000',native_profile='MAID_advertised_RSOriginal_BW_fresh_normalization_first_use')
    sources=('src/genie_diff_scanner/models/maid_rsbw.py','src/genie_diff_scanner/models/maid_xsec.py','src/genie_diff_scanner/models/maid_rs_xsec.py','src/genie_diff_scanner/models/maid_helicity.py','src/genie_diff_scanner/models/maid_rs_helicity.py','src/genie_diff_scanner/models/res_em.py','src/genie_diff_scanner/models/res_weak.py','scripts/validate_maid_rsbw_refined.py')
    source={p:sha(ROOT/p) for p in sources};gates=dict(value=2e-11,width_fd=2e-6);signature=digest(dict(native=native.identity_hash,source=source,gates=gates,profiles=PROFILES));cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,profiles={});assert saved['signature']==signature
    fixture=json.loads((ROOT/'audit/full-port-execution-2026-10-31/maid/density-pilot-v2/Default-fixture.json').read_text());names=list(fixture['native'][0]['resonances'])
    rows=[[hit,11,name,4.,w,q] for hit in (2212,2112) for name in names for w,q in ((1.02,.1),(1.3,.1),(1.55,.7),(1.8,.3))]
    for profile in PROFILES:
        record=saved['profiles'].setdefault(profile,dict(checks=[]))
        with heavy('MAID RS BW owning nominal '+profile):data=native(profile,rows)
        meta=data[0];fn,c,counts=function(meta,rows,data[1:]);theta=jnp.asarray([meta['width_parameters'][k] for k in m.WIDTH_KEYS],dtype=jnp.float64);expected=np.asarray([[v['value'],v['bw']] for v in data[1:]])
        scale=np.maximum(abs(expected),np.maximum(np.max(abs(expected),axis=0)*1e-10,1e-18));flags=[(v['provider_valid'],v['valid_kinematics'],v['pass_native_cap']) for v in data[1:]]
        if 'jacobian' not in record:
            with heavy('MAID RS BW pure value/three-width Jacobian '+profile):
                value=np.asarray(fn(theta));jac=np.asarray(jax.jacfwd(fn)(theta));error=float(np.max(abs(value-expected)/scale));norms={name:float(res_weak.normalization(dict(zip(m.WIDTH_KEYS,theta)),c,res_em.NAMES.index(name),counts[res_em.NAMES.index(name)])) for name in names}
                assert np.isfinite(value).all() and np.isfinite(jac).all() and error<gates['value'],error
                np.testing.assert_allclose(list(norms.values()),[meta['resonances'][name]['normalization'] for name in names],rtol=3e-13)
            record.update(value=value.tolist(),jacobian=jac.tolist(),native_scaled=error,norms=norms);atomic_json(cp,saved)
        jac=np.asarray(record['jacobian']);atomic_json(out/(profile+'-fixture.json'),dict(rows=rows,native=data,counts=counts,constants=c._asdict(),source_hashes=source))
        for col,key in enumerate(m.WIDTH_KEYS):
            if any(c['key']==key for c in record['checks']):continue
            checks=[];parameter=float(theta[col])
            with heavy('MAID RS BW width native FD '+profile+' '+key):
                for fraction in (1e-6,2.5e-7):
                    step=fraction*abs(parameter);pair=[]
                    for sign in (-1,1):
                        changed=native(profile,rows,{'model::'+key:parameter+sign*step})
                        assert changed[0]['width_parameters'][key]==parameter+sign*step
                        assert res_weak.normalization_counts(changed[0]['width_parameters'],c)==counts
                        assert width_mesh_signature(changed[0],c,counts)==width_mesh_signature(meta,c,counts)
                        assert [(v['provider_valid'],v['valid_kinematics'],v['pass_native_cap']) for v in changed[1:]]==flags
                        pair.append(np.asarray([[v['value'],v['bw']] for v in changed[1:]]))
                    fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[...,col])*abs(parameter)/scale));check=dict(step=step,scaled_error=error,native_fd=fd.tolist());atomic_json(out/'latest-fd.json',dict(profile=profile,key=key,check=check));assert error<gates['width_fd'],(profile,key,error);checks.append(check)
            record['checks'].append(dict(key=key,steps=checks));atomic_json(cp,saved);print('MAID RS BW width saved',profile,key,flush=True)
    atomic_json(out/'summary.json',dict(state='passed_named_RS_BW_value_and_three_width_control_pilot',source_hashes=source,native_identity_hash=native.identity_hash,gates=gates,points=3*len(rows),profiles={k:dict(native_scaled=v['native_scaled'],width_checks=len(v['checks']),maximum_scaled_fd=max(s['scaled_error'] for c in v['checks'] for s in c['steps'])) for k,v in saved['profiles'].items()},scope='Three advertised named free p/n electron profiles, current normalization count cells. Other XML columns, outgoing projection, integrals, count/cap boundaries and runtime standalone still unqualified.'))
if __name__=='__main__':main()
