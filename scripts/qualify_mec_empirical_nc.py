#!/usr/bin/env python3
"""Fresh all-active XML finite differences for normal empirical NC totals.

This is the explicit stationary, on-shell, LocalFGM-type suppression profile.
QELXSec is evaluated at two requested native tolerances; its internal error,
status and evaluation count are not exposed by its scalar Integral interface.
The independent deterministic refinement and native-tolerance comparison are
therefore mandatory, rather than inferring convergence from a native return.
"""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
from direct_native_campaign import sha
from validate_nuclear_qel_suppression import campaign,parameters,target
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import mec_empirical_nc as nc
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'scripts/validate_nuclear_qel_suppression.py',ROOT/'reference/nuclear_qel_suppression.cxx']
    files += [ROOT/'src/genie_diff_scanner/models'/x for x in ('nuclear_qel_suppression.py','mec_empirical_nc.py','nuclear_general.py','free_weak.py','mec_empirical.py')]
    sources={str(p.relative_to(ROOT)):sha(p) for p in files}
    rows=[[1000180400,2000000201,probe,e,0.,0.,1] for probe,e in ((14,1.),(-14,1.),(16,3.))]+[[1000060120,2000000200,-12,1.,0.,0.,1]]
    profile=dict(sources=sources,rows=rows,orders=[16,24,36],native_tolerances=[1e-9,1e-11],steps=[2e-4,5e-5],fd_gate=3e-6,value_gate=3e-8,gradient_refinement_gate=3e-7)
    path=out/'processing-identity.json'
    if path.exists():assert json.loads(path.read_text())==profile,'Immutable profile mismatch; retain prior output'
    atomic_json(path,profile);(out/'validator-source.py').write_bytes(Path(__file__).read_bytes())
    started=time.monotonic()
    with Slot():
        native=campaign(out)
        refs=[native('EmpiricalNC',rows,{'integrator::gsl-relative-tolerance':tol}) for tol in profile['native_tolerances']]
        for ref,tol in zip(refs,profile['native_tolerances']):
            assert ref[0]['uses_local_density'] and ref[0]['integrator_registry']['gsl-relative-tolerance']['value']==tol
            assert all(x['proton_radius']==x['neutron_radius']==0. for x in ref[1:])
        p=dict(ahrens=parameters(refs[-1][0]),empirical={k:jnp.asarray(refs[-1][0]['empirical_registry'][k]['value'],dtype=jnp.float64) for k in ('EmpiricalMEC-APower','EmpiricalMEC-FracNCQE','EmpiricalMEC-FracPN_NC')})
        flat,unravel=ravel_pytree(p);columns=[(c,k) for c in sorted(p) for k in sorted(p[c])]
        hbarc=refs[-1][0]['hbarc'];reference=np.array([r['value'] for r in refs[-1][1:]])
        np.testing.assert_allclose([r['value'] for r in refs[0][1:]],reference,rtol=profile['value_gate'],atol=0.)
        atomic_json(out/'fixture.json',dict(parameters={c:{k:float(v) for k,v in pp.items()} for c,pp in p.items()},rows=rows,header=refs[-1][0],native=refs[-1][1:],columns=columns))
        checks=[]
        for order in profile['orders']:
            rule=gauss_legendre(order)
            def evaluate(x):
                par=unravel(x);results=[nc.normal_nc_total(par,row[3],rule,target=target(row[0]),probe_pdg=row[2],cluster={2000000200:'nn',2000000201:'pn',2000000202:'pp'}[row[1]],hbarc=hbarc) for row in rows]
                return nc.NCResult(*(jnp.stack([getattr(r,key) for r in results]) for key in ('value','value_status','gradient_status')))
            result=jax.jit(evaluate)(flat)
            assert np.all(np.asarray(result.value_status)<=Status.PHYSICAL_ZERO) and np.all(np.asarray(result.gradient_status)<=Status.PHYSICAL_ZERO)
            values=np.asarray(result.value);jac=np.asarray(jax.jit(jax.jacfwd(lambda x:evaluate(x).value))(flat))
            assert np.isfinite(jac).all()
            checks.append(dict(order=order,values=values.tolist(),jacobian=jac.tolist()))
            atomic_json(out/'refinement-progress.json',checks)
            print(f'Empirical NC pure value/gradient rule {order} complete',flush=True)
        base=np.asarray(checks[-1]['values']);jac=np.asarray(checks[-1]['jacobian']);scales=np.maximum(np.abs(np.asarray(flat)),.1)
        value_refine=float(np.max(np.abs(base-np.asarray(checks[-2]['values']))/np.abs(base)))
        grad_refine=float(np.max(np.abs(jac-np.asarray(checks[-2]['jacobian']))*scales[None,:]/np.abs(base[:,None])))
        np.testing.assert_allclose(base,reference,rtol=profile['value_gate'],atol=0.)
        assert value_refine<profile['value_gate'] and grad_refine<profile['gradient_refinement_gate'],(value_refine,grad_refine)
        atomic_json(out/'refinement.json',dict(passed=True,value_relative=value_refine,gradient_scaled=grad_refine,rules=checks,native_tolerance_values=[[r['value'] for r in ref[1:]] for ref in refs],native_diagnostics='QELXSec scalar Integral does not expose error/status/NEval; acceptance uses independent refinement and requested-tolerance comparison'))
    columns_out=[]
    for column,(consumer,key) in enumerate(columns):
        with Slot():
            for fraction in profile['steps']:
                h=float(scales[column])*fraction;values=[]
                for sign in (-1,1):
                    override=float(flat[column])+sign*h
                    ref=native('EmpiricalNC',rows,{'integrator::gsl-relative-tolerance':1e-11,consumer+'::'+key:override})
                    assert ref[0][consumer+'_registry'][key]['value']==override
                    values.append(np.array([r['value'] for r in ref[1:]]))
                fd=(values[1]-values[0])/(2*h);error=np.abs(fd-jac[:,column])*scales[column]/np.abs(base)
                check=dict(consumer=consumer,key=key,step=h,ad=jac[:,column].tolist(),native_fd=fd.tolist(),scaled_errors=error.tolist(),passed=bool(np.all(error<profile['fd_gate'])))
                atomic_json(out/f'fd-{consumer}-{key}-{fraction:g}.json',check)
                assert check['passed'],check
                columns_out.append(check)
            atomic_json(out/'progress.json',dict(completed_columns=column+1,total_columns=len(columns),checks=columns_out))
            print(f'Empirical NC XML {column+1}/{len(columns)} {consumer}::{key} passed both native steps',flush=True)
    assert sources=={str(p.relative_to(ROOT)):sha(p) for p in files}
    atomic_json(out/'qualification.json',dict(passed=True,active_xml_columns=len(columns),two_step_checks=len(columns_out),native_total_cases=len(rows),maximum_scaled_fd_error=max(max(c['scaled_errors']) for c in columns_out),value_refinement=value_refine,gradient_refinement=grad_refine,new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-started,sources=sources,scope='Actual normal empirical NC total with both live selected nuclear Ahrens/QELXSec children and explicit LocalFGM-type suppression; tight native numerical profile, no full-tune or alternative nuclear-profile claim'))
    print('Empirical NC all-active XML total qualification passed',flush=True)

if __name__=='__main__':main()
