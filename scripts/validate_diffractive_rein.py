#!/usr/bin/env python3
"""Bounded current-state Rein diffraction oracle, preserving fresh-state checks."""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import diffractive_rein as m
from genie_diff_scanner.models.inelastic_phase_space import Constants as PhaseConstants
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def campaign(out):
    paths=[ROOT/'reference/diffractive_rein.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/diffractive-rein-build-command.json']
    paths += [GENIE/'src'/p for p in ('Physics/Diffractive/XSection/ReinDFRPXSec.cxx','Physics/Diffractive/XSection/DFRXSec.cxx','Framework/Utils/HadXSUtils.cxx','Framework/Utils/HadXSUtils.h','Framework/EventGen/XSecAlgorithmI.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/Interaction.cxx','Framework/Interaction/Kinematics.cxx','Framework/Interaction/InitialState.cxx','Framework/Interaction/Target.cxx','Framework/Utils/KineUtils.cxx','Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Conventions/Constants.h','Framework/Conventions/Controls.h','Framework/Conventions/Units.h')]
    return DirectCampaign(out,ROOT/'out/reference/diffractive_rein',paths,genie=GENIE,timeout=120,native_profile='ReinDFRPXSec_Default_freeH1_stationary;mode0_fresh_state;mode1_explicit_UpdateWQ2FromXY_before_native_XSec;no_skip_bits;not_native_DFRXSec_integral')


def inputs(header):
    p={k:jnp.asarray(header['registry'][k]['value'],dtype=jnp.float64) for k in m.PARAMETER_KEYS[:2]}
    p['phase::DFR-t-max']=jnp.asarray(header['phase_registry']['DFR-t-max']['value'],dtype=jnp.float64)
    table=m.PionTable(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in header['table'].items()})
    return p,table,m.Constants(**header['constants']),PhaseConstants(**header['phase_constants'])


def options(row,ref,header):
    return dict(mass=ref['mass'],lepton_mass=ref['lepton_mass'],current='CC' if row[1] else 'NC')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/diffractive_rein.py',ROOT/'src/genie_diff_scanner/models/inelastic_phase_space.py',ROOT/'reference/diffractive_rein.cxx']
    sources={str(p.relative_to(ROOT)):sha(p) for p in paths};ip=out/'source-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==sources,'Preserve earlier source/profile'
    atomic_json(ip,sources);(out/'validator-source.py').write_bytes(Path(__file__).read_bytes());start=time.monotonic()
    with Slot():
        native=campaign(out);rows=[]
        for probe in (12,-12,14,-14,16,-16):
            for cc in (0,1):
                for e,x,y,t in ((.05,.05,.5,.1),(.5,.05,.5,.1),(1.,.05,.5,.1),(3.,.2,.3,.2),(3.,.05,.5,.1),(5.,.1,.4,.2),(5.,.8,.8,.1),(5.,.01,.9,.4)):
                    for mode in (0,1):rows.append([probe,cc,e,x,y,t,mode])
        raw=native('ReinDFR',rows);p,table,c,pc=inputs(raw[0]);values=[];statuses=[]
        for row,ref in zip(rows,raw[1:]):
            result=m.density(p,*row[2:6],table=table,constants=c,phase_constants=pc,**options(row,ref,raw[0]))
            values.append(float(result.value));statuses.append(int(result.value_status))
        values=np.array(values);expected=np.array([r['value'] for r in raw[1:]])
        atomic_json(out/'points.json',dict(rows=rows,native=raw[1:],values=values.tolist(),statuses=statuses))
        np.testing.assert_allclose(values,expected,rtol=3e-11,atol=1e-28)
        assert all(s<=1 for s in statuses)
        np.testing.assert_array_equal(expected[::2],expected[1::2])
        atomic_json(out/'fixture.json',dict(header=raw[0],parameters={k:float(v) for k,v in p.items()}))
        print('Rein DFR192 fresh/preupdated native points passed',flush=True)
    checks=[]
    # This is a point-profile pilot; phase-boundary integral dependence is not
    # certified by its local zero derivative. Deliberately retain that scope.
    chosen=[i for i in range(1,len(rows),2) if expected[i]>0]
    selected=[rows[i] for i in chosen];metadata=[raw[i+1] for i in chosen]
    for key in p:
        with Slot():
            fn=jax.jit(lambda pp:jnp.stack([m.density(pp,*row[2:6],table=table,constants=c,phase_constants=pc,**options(row,ref,raw[0])).value for row,ref in zip(selected,metadata)]))
            ad=np.asarray(jax.jacfwd(fn)(p)[key]);base=np.asarray(fn(p))
            for fraction in (2e-5,5e-6):
                step=max(abs(float(p[key])),.1)*fraction;fd=[]
                override=key if key.startswith('phase::') else 'model::'+key
                for sign in (-1,1):
                    shifted=dict(p);shifted[key]=p[key]+sign*step
                    result=native('ReinDFR',selected,{override:float(shifted[key])});vals=np.array([r['value'] for r in result[1:]])
                    np.testing.assert_allclose(fn(shifted),vals,rtol=3e-11,atol=1e-28);fd.append(vals)
                derivative=(fd[1]-fd[0])/(2*step);scaled=np.abs(derivative-ad)*max(abs(float(p[key])),.1)/np.maximum(abs(base),1e-28)
                check=dict(key=key,step=step,ad=ad.tolist(),native_fd=derivative.tolist(),maximum_scaled_error=float(np.max(scaled)))
                checks.append(check);atomic_json(out/'fd-progress.json',checks);assert check['maximum_scaled_error']<2e-6,check
                print('Rein DFR point XML',key,step,check['maximum_scaled_error'],flush=True)
    assert sources=={str(p.relative_to(ROOT)):sha(p) for p in paths}
    atomic_json(out/'summary.json',dict(passed=True,point_rows=len(rows),point_max_scaled=float(np.max(abs(values-expected)/np.maximum(abs(expected),1e-25))),point_derivative_outputs=len(chosen),checks=checks,sources=sources,new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-start,scope='Bounded stationary free-H1 weak fresh/current-state points only; phase tmax local derivative is not total/boundary qualification; full integral work remains'))
    print('Rein DFR point pilot passed',flush=True)
if __name__=='__main__':main()
