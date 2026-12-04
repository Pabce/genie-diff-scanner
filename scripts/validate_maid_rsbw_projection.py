"""Independent owning WQ2/Tlctl values for two named MAID RS-width profiles."""
from pathlib import Path
import argparse, json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_rsbw as point,maid_xsec,maid_rsbw_projection as projection,res_em
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
from maid_rsbw_profile import line_inputs
ROOT=Path(__file__).resolve().parents[1]; GENIE=Path('/Users/pbarham/opt/genie-dev'); BASE=ROOT/'audit/full-port-execution-2026-10-31/maid'
PROFILES=('DirectAS-RSOriginal-RSOriginalBW','DirectAS-RSOriginalP33-RSOriginalBW')
SOURCES=('src/genie_diff_scanner/models/maid_rsbw_projection.py','src/genie_diff_scanner/models/maid_projection.py','src/genie_diff_scanner/models/maid_rsbw.py','src/genie_diff_scanner/models/maid_rs_xsec.py','src/genie_diff_scanner/models/maid_rs_helicity.py','src/genie_diff_scanner/models/maid_xsec.py','src/genie_diff_scanner/models/maid_helicity.py','src/genie_diff_scanner/models/res_em.py','src/genie_diff_scanner/models/res_weak.py','scripts/validate_maid_rsbw_projection.py','scripts/maid_rsbw_projection_profile.py','scripts/maid_rsbw_profile.py')


def evaluate(meta,rows,native,indices):
    hit,probe,name=rows[indices[0]][:3]; side='proton' if hit==2212 else 'neutron'
    provider=meta[side]; r=meta['resonances'][name]
    e,w,q=(jnp.asarray([rows[i][k] for i in indices]) for k in (3,4,5))
    ep,cos=(jnp.asarray([native[i][k] for i in indices]) for k in ('eprime','cosine'))
    mi={native[i]['incident_mass'] for i in indices}; ml={native[i]['final_mass'] for i in indices}
    assert len(mi)==len(ml)==1; mi=mi.pop();ml=ml.pop()
    c=maid_xsec.Constants(**{k:meta[k] for k in maid_xsec.Constants._fields})
    options=maid_xsec.Options(**meta['options']); res=maid_xsec.ResonanceParameters(*r['parameters'])
    lc,counts=line_inputs(meta)
    kwargs=dict(resonance=name,orbital=r['orbital'],hit=hit,probe=probe,constants=c,
        options=options,selected=r['selected'],rs_source=provider['amplitude_source'],
        pole_mass=r['pole_mass'],q_convention=provider['q_convention'],line_constants=lc,
        count=counts[res_em.NAMES.index(name)])
    a=point.density(meta['parameters'],res,provider['rs_parameters'],meta['width_parameters'],e,w,q,lepton_mass=ml,**kwargs)
    b=projection.outgoing_density(meta['parameters'],res,provider['rs_parameters'],meta['width_parameters'],e,ep,cos,incident_mass=mi,final_mass=ml,**kwargs)
    jac=projection.to_wq2(e,ep,cos,mass=c.proton_mass if hit==2212 else c.neutron_mass,incident_mass=mi,final_mass=ml)[2]
    assert np.all(np.asarray(a.value_status)<=1) and np.all(np.asarray(b.value_status)<=1)
    return np.asarray(a.value),np.asarray(b.value),np.asarray(jac)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    old=BASE/'rsbw-full-rs-seal-v1/seal.json';seal=json.loads(old.read_text());assert seal['coordinates_per_profile']==95
    for p,h in seal['files'].items():assert sha(Path(p))==h,p
    owning=GENIE/'src/Physics/Resonance/XSection'
    paths=[owning/n for n in ('MAIDRESPXSec.cxx','MAIDRESPXSec.h','MAIDHelicityAmplModelEMp.cxx','MAIDHelicityAmplModelEMp.h','MAIDHelicityAmplModelEMn.cxx','RSHelicityAmplModelEMp.cxx','RSHelicityAmplModelEMn.cxx')]
    paths += [GENIE/'src/Framework/ParticleData/BaryonResUtils.cxx',GENIE/'src/Framework/Utils/BWFunc.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Utils/KineUtils.cxx',ROOT/'reference/maid_rsbw_projection.cxx',ROOT/'out/reference/maid-rsbw-projection-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/maid_rsbw_projection',paths,genie=GENIE,tune='G21_11m_00_000',native_profile='MAID_RSOriginal_width_stationary_outgoing_free_density_fresh_normalization')
    seed=BASE/'rsbw-xml-rs-v2'/f'{PROFILES[0]}-fixture.json';fixture=json.loads(seed.read_text())
    names=('P33(1232)','S11(1535)','F35(1905)','F37(1950)')
    rows=[[hit,probe,name,10.,w,q] for hit in (2212,2112) for probe in (11,-11,13,-13,15,-15) for name in names for w,q in ((1.2,.7),(1.55,.7),(1.9,2.))]+fixture['rows']
    sources={p:sha(ROOT/p) for p in SOURCES}
    signature=digest(dict(sources=sources,rows=rows,native=native.identity_hash,prior_seal_sha256=sha(old),seed_sha256=sha(seed)))
    cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,profiles=[])
    assert saved['signature']==signature
    for profile in PROFILES:
        if any(v['profile']==profile for v in saved['profiles']):continue
        with heavy('MAID RS BW owning outgoing native '+profile):data=native(profile,rows)
        meta=data[0];assert meta['profile']==profile
        partial=out/(profile+'-groups.json');groups=json.loads(partial.read_text()) if partial.exists() else dict(signature=signature,groups=[])
        assert groups['signature']==signature
        values=np.zeros(len(rows));projected=values.copy();jacobians=values.copy()
        for hit in (2212,2112):
            for probe in (11,-11,13,-13,15,-15):
                tag=f'{hit}:{probe}';record=next((g for g in groups['groups'] if g['tag']==tag),None)
                if record is None:
                    with heavy('MAID RS BW outgoing group '+profile+' '+tag):
                        ix=[];vs=[];ps=[];js=[]
                        for name in meta['resonances']:
                            indices=[i for i,r in enumerate(rows) if r[:3]==[hit,probe,name]]
                            if not indices:continue
                            v,p,j=evaluate(meta,rows,data[1:],indices);ix+=indices;vs+=v.tolist();ps+=p.tolist();js+=j.tolist()
                        record=dict(tag=tag,indices=ix,value=vs,projected=ps,jacobian=js)
                        groups['groups'].append(record);atomic_json(partial,groups)
                    print('Saved MAID RS BW outgoing group',profile,tag,flush=True)
                values[record['indices']]=record['value'];projected[record['indices']]=record['projected'];jacobians[record['indices']]=record['jacobian']
        expected=np.array([r['value'] for r in data[1:]]);pn=np.array([r['projected_value'] for r in data[1:]]);jn=np.array([r['jacobian'] for r in data[1:]])
        error=float(np.max(abs(values-expected)/np.maximum(abs(expected),1e-18)))
        perror=float(np.max(abs(projected-pn)/np.maximum(abs(pn),1e-18)))
        jerror=float(np.max(abs(jacobians-jn)/abs(jn)))
        assert max(error,perror,jerror)<2e-11,(profile,error,perror,jerror)
        for row,r in zip(rows,data[1:]):
            assert r['actual_a']==1 and r['actual_z']==(row[0]==2212) and r['assume_free'] and r['valid_process']
            assert abs(r['cosine'])<1 and r['incident_mass']==r['final_mass']==r['lepton_mass']
        report=dict(profile=profile,points=len(rows),maximum_density_scaled=error,maximum_projection_scaled=perror,maximum_relative_jacobian=jerror,zeros=int(np.count_nonzero(expected==0)))
        atomic_json(out/(profile+'-fixture.json'),dict(rows=rows,native=data,source_hashes=sources))
        atomic_json(out/(profile+'-comparison.json'),report|dict(value=values.tolist(),projected=projected.tolist(),jacobian=jacobians.tolist()))
        saved['profiles'].append(report);atomic_json(cp,saved);print('Saved projection profile',report,flush=True)
    atomic_json(out/'summary.json',dict(passed=True,points=len(rows)*len(PROFILES),profiles=saved['profiles'],source_hashes=sources,native_identity_hash=native.identity_hash,prior_seal_sha256=sha(old),scope='Two named RSOriginal-width free stationary outgoing point profiles, six signed charged flavors E10 representative resonances and exact E4 electron XML states. No XML transport, bins, totals, nuclear or general-boundary promotion in this value pilot.'))


if __name__=='__main__':main()
