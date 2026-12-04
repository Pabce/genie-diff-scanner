#!/usr/bin/env python3
"""Bounded native RQEFG and fixed-state LocalFGM-type Ahrens/empirical NC pilot."""
import argparse,json,math,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.core.contracts import Target,Status
from genie_diff_scanner.models import nuclear_qel_suppression as suppression,mec_empirical_nc as nc,free_weak
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def campaign(out):
    sources=[ROOT/'reference/nuclear_qel_suppression.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/nuclear-qel-suppression-build-command.json']
    sources += [GENIE/'src'/p for p in ('Physics/NuclearState/NuclearUtils.cxx','Physics/NuclearState/NuclearData.cxx','Physics/NuclearState/LocalFGM.cxx','Physics/NuclearState/NuclearModelMap.cxx','Physics/NuclearState/FermiMomentumTable.cxx','Physics/NuclearState/FermiMomentumTablePool.cxx','Physics/QuasiElastic/XSection/AhrensNCELPXSec.cxx','Physics/QuasiElastic/XSection/QELXSec.cxx','Physics/Multinucleon/XSection/EmpiricalMECPXSec2015.cxx','Framework/Interaction/Interaction.cxx','Framework/Interaction/Target.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Utils/KineUtils.cxx','Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Conventions/Constants.h','Framework/Conventions/Units.h')]
    return DirectCampaign(out,ROOT/'out/reference/nuclear_qel_suppression',sources,genie=GENIE,timeout=180,
        native_profile='explicit_stationary_Ahrens_QELXSec_and_normal_empirical_NC; actual_empty_target_model_type_suppression_branch')


def target(pdg):return Target(pdg,(pdg//10)%1000,(pdg//10000)%1000)


def parameters(header):
    return {k:jnp.asarray(header['ahrens_registry'][k]['value'],dtype=jnp.float64) for k in free_weak.AHRENS_KEYS}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/'reference/nuclear_qel_suppression.cxx']+[ROOT/'src/genie_diff_scanner/models'/p for p in ('nuclear_qel_suppression.py','mec_empirical_nc.py','nuclear_general.py','free_weak.py','mec_empirical.py')]
    sources={str(p.relative_to(ROOT)):sha(p) for p in paths};ip=out/'source-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==sources,'Preserve prior evidence after source changes'
    atomic_json(ip,sources);(out/'validator-source.py').write_bytes(Path(__file__).read_bytes())
    started=time.monotonic()
    with Slot():
        native=campaign(out);rows=[]
        for mass in (.83,.938272081):
            for ki,kf in ((.18,.18),(.242,.259),(.28,.22),(.31,.31)):
                for q in (.003,.03,.09,.15,.19,.23,.27,.33,.41,.55,.75,.9):
                    q2=2*q*q/(math.sqrt(1+(q/mass)**2)+1);rows.append([q2,mass,ki,kf,.5])
        raw=native('RQEFG',rows);x=jnp.array(rows)
        fn=jax.jit(lambda xx:suppression.rqefg(xx[:,0],xx[:,1],xx[:,2],xx[:,3],pmax=xx[:,4]))
        values=np.asarray(fn(x).value);expected=np.array([r['value'] for r in raw[1:]])
        np.testing.assert_allclose(values,expected,rtol=3e-12,atol=2e-14)
        atomic_json(out/'rqefg-points.json',dict(rows=rows,native=raw[1:],standalone=values.tolist(),maximum_absolute_error=float(np.max(abs(values-expected)))))
        centre=jnp.array([.12,.938272081,.242,.259,.5]);grad=np.asarray(jax.jacfwd(lambda xx:suppression.rqefg(*xx[:4],pmax=xx[4]).value)(centre));fdrows=[];spec=[]
        for col in range(5):
            for fraction in (2e-5,1e-5):
                h=float(centre[col])*fraction
                for sign in (-1,1):
                    row=np.array(centre);row[col]+=sign*h;fdrows.append(row.tolist())
                spec.append((col,h))
        fddata=native('RQEFG',fdrows)[1:];checks=[]
        for i,(col,h) in enumerate(spec):
            fd=(fddata[2*i+1]['value']-fddata[2*i]['value'])/(2*h);error=abs(fd-grad[col])*float(centre[col]);assert error<2e-8,(col,error)
            checks.append(dict(coordinate=col,step=h,ad=float(grad[col]),native_fd=fd,scaled_error=error))
        atomic_json(out/'rqefg-derivatives.json',checks)
        endpoint=native('RQEFG',[[0.,.938272081,.242,.259,.5]])[1]
        assert endpoint['value'] is None and not endpoint['finite']
        assert suppression.rqefg(0.,.938272081,.242,.259).value_status==Status.UNQUALIFIED
        atomic_json(out/'rqefg-zero-endpoint.json',dict(native=endpoint,disposition='Native singular endpoint remains unqualified; no invented finite limit.'))
        print('RQEFG value/input-derivative pilot passed',flush=True)
    with Slot():
        rows=[]
        for pdg in (1000060120,1000180400):
            for hit in (2212,2112):
                for probe in (14,-14):
                    for radius in (0.,2.):
                        for q2 in (.001,.02,.2,1.):rows.append([pdg,hit,probe,1.,q2,radius,0])
        direct=native('AhrensNC',rows);assert direct[0]['uses_local_density'],'Actual empty-target branch is not this profile'
        p=parameters(direct[0]);hbarc=direct[0]['hbarc'];values=[];statuses=[]
        for row,ref in zip(rows,direct[1:]):
            pdg,hit,probe,e,q,r,_=row
            assert ref['hit_p4_mass']==ref['hit_mass'], 'Stationary on-shell profile mismatch'
            result=nc.ahrens_local_density(p,e,q,target=target(pdg),probe_pdg=probe,hit_pdg=hit,radius=r,mass=ref['hit_mass'],hbarc=hbarc)
            values.append(float(result.value));statuses.append(int(result.value_status))
        np.testing.assert_allclose(values,[r['value'] for r in direct[1:]],rtol=4e-12,atol=1e-27)
        assert all(v<=int(Status.PHYSICAL_ZERO) for v in statuses)
        atomic_json(out/'ahrens-points.json',dict(rows=rows,header=direct[0],parameters={k:float(v) for k,v in p.items()},native=direct[1:],standalone=values,statuses=statuses))
        print('Nuclear Ahrens fixed-state point pilot passed',flush=True)
    with Slot():
        rows=[[pdg,hit,probe,1.,.1,0.,1] for pdg in (1000060120,1000180400) for hit in (2212,2112) for probe in (14,-14)]
        totals=[native('AhrensNC',rows,{'integrator::gsl-relative-tolerance':tol}) for tol in (1e-7,1e-10)]
        for result,tolerance in zip(totals,(1e-7,1e-10)):
            assert result[0]['integrator_registry']['gsl-relative-tolerance']['value']==tolerance
        cases=[]
        for row,ref in zip(rows,totals[-1][1:]):
            pdg,hit,probe,e,_,radius,_=row;values=[]
            for order in (12,20,32):
                rule=gauss_legendre(order)
                result=jax.jit(lambda par:nc.ahrens_local_total(par,e,rule,target=target(pdg),probe_pdg=probe,hit_pdg=hit,radius=radius,mass=ref['hit_mass'],hbarc=hbarc))(p)
                assert result.value_status<=Status.PHYSICAL_ZERO and result.gradient_status<=Status.PHYSICAL_ZERO,result
                values.append(float(result.value))
            np.testing.assert_allclose(values[-2:],ref['value'],rtol=2e-8,atol=1e-26)
            cases.append(dict(input=row,native=ref,values=values))
            atomic_json(out/'ahrens-total-progress.json',cases)
        print('Nuclear Ahrens native QELXSec total pilot passed',flush=True)
    with Slot():
        rows=[[pdg,pair,probe,1.,0.,0.,1] for pdg in (1000060120,1000180400) for pair in (2000000200,2000000201,2000000202) for probe in (14,-14)]
        normal=native('EmpiricalNC',rows,{'integrator::gsl-relative-tolerance':1e-10})
        assert normal[0]['integrator_registry']['gsl-relative-tolerance']['value']==1e-10
        assert normal[0]['uses_local_density'];p=parameters(normal[0]);ep={k:jnp.asarray(normal[0]['empirical_registry'][k]['value'],dtype=jnp.float64) for k in ('EmpiricalMEC-APower','EmpiricalMEC-FracNCQE','EmpiricalMEC-FracPN_NC')}
        joint=dict(ahrens=p,empirical=ep);rule=gauss_legendre(32);checks=[]
        for row,ref in zip(rows,normal[1:]):
            pdg,pair,probe,e,*_=row;assert ref['proton_radius']==ref['neutron_radius']==0.
            cluster={2000000200:'nn',2000000201:'pn',2000000202:'pp'}[pair]
            result=jax.jit(lambda pp:nc.normal_nc_total(pp,e,rule,target=target(pdg),probe_pdg=probe,cluster=cluster,hbarc=hbarc))(joint)
            assert result.value_status<=Status.PHYSICAL_ZERO and result.gradient_status<=Status.PHYSICAL_ZERO,result
            np.testing.assert_allclose(result.value,ref['value'],rtol=2e-8,atol=1e-26)
            checks.append(dict(input=row,native=ref,value=float(result.value)))
            atomic_json(out/'empirical-normal-progress.json',checks)
        atomic_json(out/'empirical-normal-fixture.json',dict(header=normal[0],parameters={c:{k:float(v) for k,v in values.items()} for c,values in joint.items()},cases=checks))
    assert sources=={str(p.relative_to(ROOT)):sha(p) for p in paths}
    atomic_json(out/'pilot.json',dict(passed=True,rqefg_points=len(expected),ahrens_points=len(direct)-1,ahrens_totals=len(totals[-1])-1,empirical_normal_totals=len(checks),new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-started,sources=sources,scope='LocalFGM-type fixed-state Ahrens/normal empirical NC value pilot plus low-level suppression derivatives; all-active XML total FD remains a separate qualification.'))
    print('Nuclear suppression / normal empirical NC bounded value pilot passed',flush=True)

if __name__=='__main__':main()
