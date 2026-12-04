"""Bounded regular RS-provider MAID total: pure refinement and independent native rules."""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_integrals as m,maid_xsec as point
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
SOURCES=('src/genie_diff_scanner/models/maid_integrals.py','src/genie_diff_scanner/models/maid_xsec.py','src/genie_diff_scanner/models/maid_rs_xsec.py','src/genie_diff_scanner/models/maid_helicity.py','src/genie_diff_scanner/models/maid_rs_helicity.py','src/genie_diff_scanner/models/res_mk_panels.py','scripts/validate_maid_rs_integrals.py')


def function(meta,row,lepton_mass,orders):
    hit,probe,name,e=row;side='proton' if hit==2212 else 'neutron';hp=meta[side];item=meta['resonances'][name]
    p={k:jnp.asarray(v,dtype=jnp.float64) for k,v in meta['parameters'].items()}
    res=point.ResonanceParameters(*map(jnp.asarray,item['parameters']));provider={k:jnp.asarray(v,dtype=jnp.float64) for k,v in hp['parameters'].items()}
    constants=point.Constants(*(meta[k] for k in ('alpha','proton_mass','neutron_mass','photon_test','small_number','q2_min')))
    def evaluate(v):
        pars=p|{'Wcut':v[0],'PionMass':v[1],'RES-EM-XSecScale':v[2]}
        resonance=res._replace(mass=v[3],width=v[4]);child=provider|{'RSVectorMass':v[5]}
        return m.regular_total(pars,resonance,child,e,resonance=name,orbital=item['orbital'],hit=hit,probe=probe,
            lepton_mass=lepton_mass,constants=constants,options=point.Options(**meta['options']),
            rs_source=hp['amplitude_source'],pole_mass=item['pole_mass'],q_convention=hp['q_convention'],
            selected=item['selected'],w_order=orders[0],q_order=orders[1])
    vector=jnp.asarray([p['Wcut'],p['PionMass'],p['RES-EM-XSecScale'],res.mass,res.width,provider['RSVectorMass']])
    return evaluate,vector


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--profile',default='DirectAS-RSOriginal',choices=('DirectAS-RSOriginal','DirectAS-RSOriginalP33','RSOriginalP33','RSOriginalP33-QStar'));ap.add_argument('--cases',type=int,default=2);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    own=GENIE/'src/Physics/Resonance/XSection'
    native_paths=[own/f for f in ('MAIDRESPXSec.cxx','MAIDRESPXSec.h','MAIDRESXSecFast.cxx','MAIDRESXSecFast.h','MAIDHelicityAmplModelEMp.cxx','MAIDHelicityAmplModelEMp.h','MAIDHelicityAmplModelEMn.cxx','RSHelicityAmplModelEMp.cxx','RSHelicityAmplModelEMn.cxx','RSHelicityAmplModelI.h')]+[GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Utils/KineUtils.cxx',ROOT/'reference/maid_rs_integrals.cxx',ROOT/'out/reference/maid-rs-integrals-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/maid_rs_integrals',native_paths,genie=GENIE,tune='G21_11m_00_000',native_profile='MAID_RS_provider_fresh_regular_total_independent_Gauss_and_owning_geometry_adaptive')
    rows=[[2212,11,'P33(1232)',4.],[2112,-11,'P33(1232)',4.],[2212,11,'S11(1535)',4.],[2112,11,'D13(1520)',4.],[2212,13,'P33(1232)',4.],[2112,-15,'P33(1232)',12.]][:args.cases]
    rules=[(20,32),(32,48)];gates=dict(native_gauss=3e-11,value_refinement=2e-6,gradient_refinement=2e-5,native_adaptive=3e-6)
    source={p:sha(ROOT/p) for p in SOURCES};signature=digest(dict(source=source,native=native.identity_hash,rows=rows,rules=rules,gates=gates,profile=args.profile))
    path=out/'progress.json';saved=json.loads(path.read_text()) if path.exists() else dict(signature=signature,cases=[]);assert saved['signature']==signature
    for i,row in enumerate(rows):
        if any(v['index']==i for v in saved['cases']):continue
        results=[]
        for order in rules:
            target=out/f'case-{i}-rule-{order[0]}-{order[1]}.json'
            if target.exists():results.append(json.loads(target.read_text()));continue
            with heavy(f'MAID regular total case{i} native/pure rule{order}'):
                data=native(args.profile,[row+[0,*order]]);meta,item=data
                assert meta['bare_precalc'] is False and meta['spline_list_empty'] and not meta['breit_wigner_norm']
                assert item['assume_free'] and item['actual_a']==1 and item['actual_z']==(row[0]==2212)
                fn,v=function(meta,row,item['lepton_mass'],order);pure=fn(v);value=float(pure.value)
                derivative=np.asarray(jax.jacfwd(lambda x:fn(x).value)(v));expected=item['value']
                error=abs(value-expected)/max(abs(expected),1e-18)
                result=dict(index=i,row=row,order=order,value=value,native=expected,gradient=derivative.tolist(),native_scaled=error,native_calls=item['native_xsec_calls'],status=int(pure.value_status))
                atomic_json(target,result)
                assert result['status']<=1 and np.isfinite(derivative).all() and error<gates['native_gauss'],result
                atomic_json(out/f'case-{i}-fixture.json',dict(row=row,native=data,source_hashes=source))
            results.append(result);print('MAID total rule checkpoint',result,flush=True)
        coarse,fine=results
        refine=abs(coarse['value']-fine['value'])/max(abs(fine['value']),1e-18)
        gradient=np.asarray(fine['gradient']);gradient_refine=float(np.max(abs(np.asarray(coarse['gradient'])-gradient)/np.maximum(abs(gradient),1e-10)))
        assert refine<gates['value_refinement'] and gradient_refine<gates['gradient_refinement'],(i,refine,gradient_refine)
        adaptive=[]
        for tolerance in (1e-6,2e-7):
            target=out/f'case-{i}-adaptive-{tolerance}.json'
            if target.exists():item=json.loads(target.read_text())
            else:
                with heavy(f'MAID independent owning-geometry adaptive case{i} tol{tolerance}'):
                    data=native(args.profile,[row+[1,tolerance,1000000]]);item=data[1]
                    atomic_json(target,item)
            assert item['status']==0 and item['evaluations']<item['arg2'] and item['negative_native_samples']==0,item
            error=abs(item['value']-fine['value'])/max(abs(fine['value']),1e-18)
            assert error<gates['native_adaptive'],(i,tolerance,error)
            adaptive.append(dict(tolerance=tolerance,native=item['value'],scaled=error,error_estimate=item['error'],evaluations=item['evaluations']))
        result=dict(index=i,row=row,value=fine['value'],native_scaled=fine['native_scaled'],value_refinement=refine,gradient_refinement=gradient_refine,adaptive=adaptive)
        saved['cases'].append(result);atomic_json(path,saved);print('MAID total case saved',result,flush=True)
    atomic_json(out/'summary.json',dict(state='passed_bounded_RS_provider_regular_total_value_and_six_direction_refinement_pilot',source_hashes=source,native_identity_hash=native.identity_hash,profile=args.profile,cases=saved['cases'],gates=gates,XML_derivatives_qualified=False,scope='Explicit no-cache MAIDW2/PionOnly regular total; adaptive owning-geometry observer separate from literal default numerical Integral. No broad mass/energy/domain qualification.'))
if __name__=='__main__':main()
