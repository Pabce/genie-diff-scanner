#!/usr/bin/env python3
"""Source/runtime-locked bounded RS coherent point and native-domain pilot."""
import argparse,json,time,os,shutil
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import coherent_rs as m
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def campaign(out):
    paths=[ROOT/'reference/coherent_rs.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/coherent-rs-build-command.json']
    paths += [GENIE/'src'/p for p in ('Physics/Coherent/XSection/ReinSehgalCOHPiPXSec.cxx','Physics/Coherent/XSection/COHXSec.cxx','Framework/Utils/HadXSUtils.cxx','Framework/Utils/HadXSUtils.h','Framework/EventGen/XSecAlgorithmI.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/Interaction.cxx','Framework/Interaction/InitialState.cxx','Framework/Interaction/Target.cxx','Framework/Utils/KineUtils.cxx','Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Conventions/Constants.h','Framework/Conventions/Controls.h','Framework/Conventions/Units.h')]
    return DirectCampaign(out,ROOT/'out/reference/coherent_rs',paths,genie=GENIE,timeout=180,native_profile='explicit_ReinSehgalCOHPiPXSec_Default_direct_not_G21_selected_coherent_model;no_skip_bits')


def adaptive_campaign(out):
    paths=[ROOT/'reference/coherent_rs_integral.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/coherent-rs-integral-build-command.json']
    paths += [GENIE/'src'/p for p in ('Physics/Coherent/XSection/ReinSehgalCOHPiPXSec.cxx','Physics/Coherent/XSection/COHXSec.cxx','Framework/Utils/HadXSUtils.cxx','Framework/Utils/HadXSUtils.h','Framework/EventGen/XSecAlgorithmI.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/Interaction.cxx','Framework/Interaction/InitialState.cxx','Framework/Interaction/Target.cxx','Framework/Utils/KineUtils.cxx','Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Conventions/Constants.h','Framework/Conventions/Controls.h','Framework/Conventions/Units.h')]
    return DirectCampaign(out,ROOT/'out/reference/coherent_rs_integral',paths,genie=GENIE,timeout=180,native_profile='separate_native_RS_xy_adaptive_hadxs_PCAC_panels_abs1e-14_scaled;error_status_NEval_cap;not_COHXSec_numerical_algorithm')


def reuse_native(native,previous):
    if previous is None:return
    assert native.identity==json.loads((previous/'identity.json').read_text()),'Native source/runtime/config identity changed'
    records={}
    for source in sorted((previous/'cache').rglob('*')):
        if not source.is_file():continue
        target=native.cache/source.relative_to(previous/'cache');target.parent.mkdir(parents=True,exist_ok=True)
        digest=sha(source)
        if target.exists():assert sha(target)==digest
        else:os.link(source,target)
        records[str(source.resolve())]=digest
    atomic_json(native.output/'reuse-inputs.json',records)


def inputs(header):
    p={k:jnp.asarray(header['registry'][k]['value'],dtype=jnp.float64) for k in m.PARAMETER_KEYS}
    table=m.PionTable(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in header['table'].items()})
    return p,table,m.Constants(**header['constants'])


def options(row,ref,header):
    return dict(mass_number=(row[0]//10)%1000,target_mass=ref['target_mass'],lepton_mass=ref['lepton_mass'],current='CC' if row[2] else 'NC',modified_pcac=header['registry']['COH-UseModifiedPCAC']['value'])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--reuse',type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'src/genie_diff_scanner/models/coherent_rs.py',ROOT/'reference/coherent_rs.cxx',ROOT/'reference/coherent_rs_integral.cxx']
    sources={str(p.relative_to(ROOT)):sha(p) for p in files};ip=out/'source-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==sources,'Preserve prior source profile'
    atomic_json(ip,sources);(out/'validator-source.py').write_bytes(Path(__file__).read_bytes());start=time.monotonic()
    with Slot():
        native=campaign(out);reuse_native(native,args.reuse);accurate=adaptive_campaign(out/'adaptive');rows=[]
        for target in (1000060120,1000180400):
            for probe in (12,-12,14,-14,16,-16):
                for cc in (0,1):
                    for e,x,y in ((.05,.05,.5),(1.,.02,.4),(5.,.04,.5),(5.,.2,.8)):
                        rows.append([target,probe,cc,e,x,y,0])
        point_checks=[]
        for pcac in (0,1):
            raw=native('ReinSehgal',rows,{'model::COH-UseModifiedPCAC':pcac});p,table,c=inputs(raw[0]);values=[]
            for row,ref in zip(rows,raw[1:]):
                result=m.density(p,*row[3:6],table=table,constants=c,**options(row,ref,raw[0]));values.append(float(result.value))
                assert int(result.value_status)<=1,(row,result)
            expected=np.array([r['value'] for r in raw[1:]]);values=np.array(values)
            np.testing.assert_allclose(values,expected,rtol=2e-11,atol=1e-30)
            record=dict(modified_pcac=bool(pcac),rows=rows,native=raw[1:],values=values.tolist(),max_scaled_error=float(np.max(abs(values-expected)/np.maximum(abs(expected),1e-25))))
            atomic_json(out/f'points-pcac-{pcac}.json',record);point_checks.append(record['max_scaled_error'])
        atomic_json(out/'fixture.json',dict(header=raw[0],parameters={k:float(v) for k,v in p.items()}))
        print('RS coherent all-flavor point pilot passed',flush=True)
    total_checks=[]
    cases=[[1000060120,14,1,1.,.02,.4,0],[1000180400,-14,0,5.,.04,.5,0],[1000060120,16,1,5.,.04,.5,0]]
    for row in cases:
        with Slot():
            ref=native('ReinSehgal',[row]);p,table,c=inputs(ref[0]);opts=options(row,ref[1],ref[0]);refinement=[]
            for order in (8,12,20):
                print('RS coherent refinement',row[:4],order,flush=True)
                fn=jax.jit(jax.value_and_grad(lambda pp:m.integral(pp,row[3],table=table,constants=c,y_order=order,x_order=order+4,**opts).value))
                value,gradient=fn(p);value=float(value);gradient={k:float(v) for k,v in gradient.items()}
                assert np.isfinite(value) and all(np.isfinite(v) for v in gradient.values())
                refinement.append(dict(order=order,value=value,gradient=gradient));atomic_json(out/f'total-{len(total_checks)}-refinement.json',refinement)
            relative=abs(refinement[-1]['value']-refinement[-2]['value'])/abs(value)
            dg=max(abs(refinement[-1]['gradient'][k]-refinement[-2]['gradient'][k])*max(abs(float(p[k])),.1)/abs(value) for k in p)
            assert relative<2e-7 and dg<2e-6,(row,relative,dg)
            # Fresh native density at the finest live rule; unchanged native
            # XSec and physical support, not an independently normalized model.
            nd=m.nodes(row[3],table=table,constants=c,y_order=20,x_order=24,**{k:v for k,v in opts.items() if k!='mass_number'})
            x,y,w=map(np.asarray,nd[:3]);active=w!=0;x,y,w=x[active],y[active],w[active]
            nr=[row[:4]+[float(xx),float(yy),0] for xx,yy in zip(x,y)]
            sampled=native('ReinSehgal',nr);native_value=float(np.dot(w,np.array([r['value'] for r in sampled[1:]])))
            np.testing.assert_allclose(value,native_value,rtol=2e-11,atol=1e-28)
            adaptive=[]
            for tolerance in (1e-4,1e-6):
                r=row[:];r[-1]=1
                result=native('ReinSehgal',[r],{'integrator::gsl-integration-type':'adaptive','integrator::gsl-relative-tolerance':tolerance,'integrator::gsl-max-eval':1000000})
                adaptive.append(dict(requested_tolerance=tolerance,value=result[1]['value'],note='Native Integral scalar exposes no error/status/evaluation count'))
            # Native COHXSec hardcodes absolute tolerance 1 in scaled units;
            # retain its result without treating requested relative tolerance
            # as demonstrated convergence. Separate adaptive evidence follows.
            accurate_rows=[]
            for tolerance in (1e-5,1e-7):
                r=row[:4]+[tolerance,1000000,3]
                result=accurate('ReinSehgal',[r]);check=result[1]
                assert check['status']==0 and check['evaluations']<check['cap'],check
                assert all(panel['status']==0 and panel['evaluations']<panel['cap'] for panel in check['panels']),check
                assert check['error']>=0 and np.isfinite(check['error'])
                accurate_rows.append(check)
            np.testing.assert_allclose(value,accurate_rows[-1]['value'],rtol=2e-6,atol=1e-28)
            record=dict(row=row,options=opts,refinement=refinement,relative_refinement=relative,gradient_refinement=dg,native_sampled_integral=native_value,native_points=len(nr),native_adaptive_diagnostic=adaptive,separate_native_adaptive=accurate_rows)
            total_checks.append(record);atomic_json(out/'total-progress.json',total_checks);jax.clear_caches()
    assert sources=={str(p.relative_to(ROOT)):sha(p) for p in files}
    atomic_json(out/'summary.json',dict(passed=True,point_rows=len(rows)*2,point_max_scaled=max(point_checks),totals=total_checks,new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-start,sources=sources,scope='Original RS direct-profile value/refinement pilot; XML finite differences and standalone remain separate'))
    print('RS coherent pilot complete',flush=True)
if __name__=='__main__':main()
