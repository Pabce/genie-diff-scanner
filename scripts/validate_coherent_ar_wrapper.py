#!/usr/bin/env python3
"""Bounded AR Interaction-wrapper value/measure pilot with immutable receipts."""
from pathlib import Path
import argparse,json
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
    source_names=('coherent_ar_wrapper.py','coherent_ar.py','coherent_ar_current.py','coherent_ar_diagrams.py','coherent_ar_bessel.py','coherent_ar_nucleus.py','coherent_ar_eikonal.py')
    sources=[ROOT/'src/genie_diff_scanner/models'/p for p in source_names]+[Path(__file__)]
    hashes={str(p):sha(p) for p in sources};ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==hashes
    else:atomic_json(ip,hashes)
    rows=[]
    for cc in (0,1):
        for probe in (12,-12,14,-14,16,-16):
            point=(5.,3.5,.05,.12,.7) if cc and abs(probe)==16 else (1.,.65,.12,.18,.7)
            rows.append([12,6,cc,probe,*point])
    rows += [[40,18,cc,14,1.,.65,.12,.18,.7] for cc in (0,1)]
    rows += [[12,6,0,14,.1,.05,.12,.18,.7],[12,6,1,14,1.,.65,2.,.18,.7],[12,6,1,16,1.,.6,.12,.18,.7]]
    old=json.loads((ROOT/'audit/full-port-execution-2026-10-31/coherent-ar/current-pilot-v1/identity.json').read_text());genie=Path(old['genie'])
    paths=[Path(p) for p in old['files'] if '/out/reference/' not in p and not p.endswith('/reference/coherent_ar_current.cxx')]
    paths += [ROOT/'reference/coherent_ar_wrapper.cxx',ROOT/'out/reference/coherent-ar-wrapper-build-command.json']
    paths += [genie/'src'/p for p in ('Framework/Interaction/KPhaseSpace.cxx','Framework/EventGen/XSecAlgorithmI.cxx','Framework/Utils/KineUtils.cxx','Framework/Interaction/Interaction.cxx','Framework/Conventions/Controls.h','Framework/Conventions/Units.h')]
    with Slot():
        native=DirectCampaign(out,ROOT/'out/reference/coherent_ar_wrapper',paths,genie=genie,timeout=300,native_profile='fresh_unique_Interaction_pointer_per_row;ordinary_AR_wrapper_no_skip_bits;all_flavors;fivefold_and_native_2pi_transform;no_total')
        raw=native('AlvarezRusoWrapper',rows);atomic_json(out/'native.json',raw)
        import jax
        jax.config.update('jax_enable_x64',True)
        import jax.numpy as jnp
        import numpy as np
        from genie_diff_scanner.models import coherent_ar_wrapper as m,coherent_ar as direct,coherent_ar_current as current,coherent_ar_nucleus as n,coherent_ar_eikonal as e
        from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
        header=raw[0];c=current.Constants(optical=e.Constants(**header['constants']),**header['current_constants']);ew=direct.Electroweak(**header['electroweak']);wc=m.Constants(**header['wrapper_constants']);rule=gauss_legendre(128)
    reports=[]
    for i,(row,meta) in enumerate(zip(rows,raw[1:])):
        path=out/f'point-{i:02d}.json'
        if path.exists():report=json.loads(path.read_text());assert report['passed'];reports.append(report);continue
        with Slot():
            a,z,cc,probe,*point=row
            options=dict(mass_number=a,charge=z,current='CC' if cc else 'NC',probe_sign=1 if probe>0 else -1,
                         lepton_mass=meta['lepton_mass'],direct_lepton_mass=meta['direct_lepton_mass'],pion_mass=meta['direct_pion_mass'],
                         target_mass=meta['target_mass'],geometry=n.native_geometry(a),constants=c,electroweak=ew,wrapper_constants=wc,normalization_rule=rule)
            print('AR wrapper pure point',i,row,flush=True)
            result=jax.jit(lambda x:m.density(*x,**options))(jnp.asarray(point));value=float(result.value)
            polar=value*2*np.pi*np.sin(point[2])*np.sin(point[3]);error=abs(value-meta['value'])/max(abs(meta['value']),1e-30)
            coords=[float(result.x),float(result.y),float(result.q2)]
            np.testing.assert_allclose(coords,[meta['x'],meta['y'],meta['q2']],rtol=3e-12,atol=2e-14)
            np.testing.assert_allclose(meta['azimuth_reduced'],meta['value']*2*np.pi,rtol=3e-15,atol=0.)
            if meta['value']==0:assert value==0 and int(result.value_status)==1
            else:assert int(result.value_status)==0
            passed=error<2e-7;report=dict(passed=passed,row=row,native=meta,pure=value,polar_integrand=polar,coordinates=coords,relative_error=error,value_status=int(result.value_status),gradient_status=int(result.gradient_status))
            atomic_json(path,report);reports.append(report);jax.clear_caches();print('AR wrapper checkpoint',i,error,passed,flush=True);assert passed
    assert hashes=={str(p):sha(p) for p in sources}
    atomic_json(out/'summary.json',dict(passed=True,scope='Fourteen regular C12/all-sign-flavor and Ar40/muon wrapper points plus three physical zeros; value/measure pilot only, no derivative/integral/tune promotion',points=len(rows),positive=sum(r['pure']>0 for r in reports),max_relative=max(r['relative_error'] for r in reports),sources=hashes,native_new=native.calls,native_reused=native.cached))


if __name__=='__main__':main()
