"""Bounded named MAID density and native partial-width pilot, no XML closure."""
import argparse,json,math
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_xsec as m,maid_projection as projection
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
from validate_maid_helicity import RESONANCES

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path('/Users/pbarham/opt/genie-dev')
PROFILES=('Default','DirectAS-MAID2008','DirectAS-MAID2007Width','DirectAS-FullMAIDWidth',
          'DirectAS-PiNChannelBW','DirectAS-NoDRJoin','DirectAS-MAID2008LuisComparison')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--profiles',nargs='+',choices=PROFILES,default=list(PROFILES));args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    owning=GENIE/'src/Physics/Resonance/XSection'
    paths=[owning/f for f in ('MAIDRESPXSec.cxx','MAIDRESPXSec.h','MAIDHelicityAmplModelEMp.cxx',
                            'MAIDHelicityAmplModelEMn.cxx','MAIDHelicityAmpl.cxx','MAIDHelicityAmplModelEMp.h')]
    paths += [GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Utils/KineUtils.cxx',
              ROOT/'reference/maid_projection.cxx',ROOT/'out/reference/maid-projection-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/maid_projection',paths,genie=GENIE,tune='G21_11m_00_000',
        native_profile='MAID_named_MAIDW2_stationary_outgoing_density')
    source={p:sha(ROOT/p) for p in ('src/genie_diff_scanner/models/maid_xsec.py','src/genie_diff_scanner/models/maid_helicity.py','scripts/validate_maid_projection.py','src/genie_diff_scanner/models/maid_projection.py','src/genie_diff_scanner/models/maid_rs_xsec.py','src/genie_diff_scanner/models/maid_rs_helicity.py','src/genie_diff_scanner/models/res_em.py')}
    rows=[[hit,probe,res,10.,w,q] for hit in (2212,2112) for probe in (11,-11,13,-13,15,-15)
          for res in RESONANCES for w,q in ((1.2,.7),(1.55,.7),(1.9,2.))]
    rows += [[hit,11,res,4.,1.55,q] for hit in (2212,2112) for res in RESONANCES for q in (.1,.7)]
    rows += [[hit,11,'P33(1232)',4.,1.3,q] for hit in (2212,2112) for q in (.1,.7)]
    gates=dict(density_scaled=2e-11,width_scaled=2e-11)
    signature=digest(dict(native=native.identity_hash,source=source,rows=rows,gates=gates,profiles=args.profiles))
    cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,profiles=[])
    assert saved['signature']==signature
    for profile in args.profiles:
        if any(r['profile']==profile for r in saved['profiles']):continue
        with heavy('MAID owning density bounded pilot '+profile):
            data=native(profile,rows);meta=data[0];assert meta['profile']==profile and meta['tune']=='G21_11m_00_000'
            p={k:jnp.asarray(v,dtype=jnp.float64) for k,v in meta['parameters'].items()}
            c=m.Constants(*(meta[k] for k in ('alpha','proton_mass','neutron_mass','photon_test','small_number','q2_min')))
            options=m.Options(**meta['options'])
            computed=np.zeros(len(rows));projected=np.zeros(len(rows));jacobians=np.zeros(len(rows));width_values=np.zeros((len(rows),5));bw_values=np.zeros(len(rows))
            for hit in (2212,2112):
                provider=meta['proton' if hit==2212 else 'neutron'];assert provider['neutron']==(hit==2112)
                assert provider['amplitude_source']==('MAID2008' if 'MAID2008' in profile else 'MAID2007')
                hp={k:jnp.asarray(v,dtype=jnp.float64) for k,v in provider['parameters'].items()}
                for probe in (11,-11,13,-13,15,-15):
                    for name in RESONANCES:
                        indices=[i for i,row in enumerate(rows) if row[:3]==[hit,probe,name]]
                        selected=meta['resonances'][name];res=m.ResonanceParameters(*map(jnp.asarray,selected['parameters']))
                        fit=provider['fits'].get(name)
                        e,w,q=(jnp.asarray([rows[i][axis] for i in indices]) for axis in (3,4,5))
                        masses=[data[i+1]['lepton_mass'] for i in indices];assert len(set(masses))==1
                        result=m.density(p,res,hp,e,w,q,resonance=name,orbital=selected['orbital'],hit=hit,probe=probe,
                            lepton_mass=masses[0],constants=c,options=options,selected=selected['selected'],
                            coefficients=None if fit is None else jnp.asarray(fit['coefficients'],dtype=jnp.float64),
                            has=(True,True,True) if fit is None else tuple(fit['has']),
                            apply_width_scale=provider['apply_width_scale'],apply_p33_width_scale=provider['apply_p33_width_scale'])
                        computed[indices]=np.asarray(result.value)
                        incident=[data[i+1]['incident_mass'] for i in indices];assert len(set(incident))==1
                        ep,cos=(jnp.asarray([data[i+1][key] for i in indices]) for key in ('eprime','cosine'))
                        converted=projection.outgoing_density(p,res,hp,e,ep,cos,resonance=name,
                            orbital=selected['orbital'],hit=hit,probe=probe,incident_mass=incident[0],final_mass=masses[0],
                            constants=c,options=options,selected=selected['selected'],
                            coefficients=None if fit is None else jnp.asarray(fit['coefficients'],dtype=jnp.float64),
                            has=(True,True,True) if fit is None else tuple(fit['has']),
                            apply_width_scale=provider['apply_width_scale'],apply_p33_width_scale=provider['apply_p33_width_scale'])
                        projected[indices]=np.asarray(converted.value)
                        jacobians[indices]=np.asarray(projection.to_wq2(e,ep,cos,mass=c.proton_mass if hit==2212 else c.neutron_mass,incident_mass=incident[0],final_mass=masses[0])[2])
                        mass=c.proton_mass if hit==2212 else c.neutron_mass
                        widths=m.widths(res,w,mass,orbital=selected['orbital'],pion_mass=p['PionMass'],eta_mass=p['EtaNMass'],options=options)
                        width_values[indices]=np.stack([np.broadcast_to(np.asarray(v),w.shape) for v in widths],axis=-1)
                        bw_values[indices]=np.asarray(m.breit_wigner(res,w,mass,orbital=selected['orbital'],pion_mass=p['PionMass'],eta_mass=p['EtaNMass'],options=options))
            expected=np.asarray([item['value'] for item in data[1:]],float)
            expected_projection=np.asarray([item['projected_value'] for item in data[1:]],float)
            expected_jacobians=np.asarray([item['jacobian'] for item in data[1:]],float)
            projection_error=float(np.max(abs(projected-expected_projection)/np.maximum(abs(expected_projection),1e-18)))
            jacobian_error=float(np.max(abs(jacobians-expected_jacobians)/abs(expected_jacobians)))
            assert np.isfinite(projected).all() and projection_error<gates['density_scaled'],projection_error
            assert jacobian_error<gates['density_scaled'],jacobian_error
            expected_widths=np.asarray([item['widths'] for item in data[1:]],float)
            expected_bw=np.asarray([item['bw'] for item in data[1:]],float)
            assert all(item['assume_free'] and item['actual_a']==1 and item['actual_z']==(row[0]==2212) for row,item in zip(rows,data[1:]))
            error=float(np.max(abs(computed-expected)/np.maximum(abs(expected),1e-18)))
            width_error=float(np.max(abs(width_values-expected_widths)/np.maximum(abs(expected_widths),1e-12)))
            bw_error=float(np.max(abs(bw_values-expected_bw)/np.maximum(abs(expected_bw),1e-12)))
            result=dict(profile=profile,points=len(rows),maximum_scaled_projection=projection_error,maximum_relative_jacobian=jacobian_error,maximum_scaled_density=error,maximum_scaled_width=width_error,
                maximum_scaled_bw=bw_error,zeros=int(np.count_nonzero(expected==0)))
            atomic_json(out/(profile+'-comparison.json'),result|dict(values=computed.tolist(),native=expected.tolist(),projected=projected.tolist(),native_projected=expected_projection.tolist(),jacobian=jacobians.tolist(),native_jacobian=expected_jacobians.tolist(),
                widths=width_values.tolist(),native_widths=expected_widths.tolist(),bw=bw_values.tolist(),native_bw=expected_bw.tolist()))
            assert np.isfinite(computed).all() and error<gates['density_scaled'],result
            assert width_error<gates['width_scaled'] and bw_error<gates['width_scaled'],result
        atomic_json(out/(profile+'-fixture.json'),dict(rows=rows,native=data,source_hashes=source))
        saved['profiles'].append(result);atomic_json(cp,saved)
        print('MAID density pilot saved',result,flush=True)
    atomic_json(out/'summary.json',dict(state='passed_bounded_named_outgoing_projection_value_pilot_only',source_hashes=source,
        native_identity_hash=native.identity_hash,gates=gates,profiles=saved['profiles'],
        points=sum(row['points'] for row in saved['profiles']),XML_derivatives_qualified=False,
        scope='Named MAIDW2 stationary outgoing free p/n all six charged-lepton signs/flavors, explicit native massive support and massless Hand flux. No RS fallback/cap/RSOriginal BW, XML derivative, owning total or tune-routing promotion.'))


if __name__=='__main__':main()
