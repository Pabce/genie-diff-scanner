#!/usr/bin/env python3
"""Source-locked IBD native values, XML finite differences and integral checks."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign, sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import ibd

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))
MODEL='StrumiaVissaniIBDPXSec'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=[ROOT/'reference/ibd.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/ibd-build-command.json']
    for directory in ('Physics/InverseBetaDecay/XSection','Physics/QuasiElastic/XSection'):
        names=('*.[ch]*',) if 'Inverse' in directory else ('QELXSec.*',)
        for pattern in names:sources.extend((GENIE/'src'/directory).glob(pattern))
    sources += [GENIE/'src'/p for p in ('Framework/Conventions/Constants.h','Framework/Conventions/Controls.h',
        'Framework/Conventions/Units.h','Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/Interaction.cxx',
        'Framework/Interaction/InitialState.cxx','Framework/Interaction/Target.cxx','Framework/Utils/KineUtils.cxx',
        'Framework/Algorithm/Algorithm.cxx','Framework/Algorithm/AlgConfigPool.cxx','Framework/Utils/XmlParserUtils.cxx',
        'Framework/Utils/TuneId.cxx','Framework/ParticleData/PDGLibrary.cxx','Physics/XSectionIntegration/GSLXSecFunc.cxx')]
    for name in ('CommonParam.xml','StrumiaVissaniIBDPXSec.xml','KLVOxygenIBDPXSec.xml','IBDXSecMap.xml','QELXSec.xml','master_config.xml','ModelConfiguration.xml'):
        sources += [GENIE/'config'/name, GENIE/'config/G21_11a'/name]
    native=DirectCampaign(out,ROOT/'out/reference/ibd',sources,genie=GENIE)
    started=time.monotonic()
    rows=[]
    for probe,hit,target in ((-12,2212,1000010010),(12,2112,1000000010)):
        for e in (1e-5,.001,.0018,.00181,.002,.005,.02,.08,.2,.46,.48):
            lo,hi,above=ibd.q2_limits(e,probe=probe,hit=hit)
            if bool(above):
                for fraction in (.05,.25,.75,.95):rows.append([target,hit,probe,e,float(lo+fraction*(hi-lo)),0])
            else:rows.append([target,hit,probe,e,1e-8,0])
            rows.append([target,hit,probe,e,1e-8,1])
    base=native(MODEL,rows);meta=base[0]
    p={key:meta['registry'][key]['value'] for key in ibd.KEYS}
    const=ibd.Constants(**meta['constants'])
    ps=ibd.PhaseSpace(*(meta['pdg_masses'][str(k)] for k in (2212,2112,11)),meta['q2_min'])
    def predict(vector,order=64):
        pars=dict(zip(ibd.KEYS,vector));values=[]
        # Homogeneous blocks avoid thousands of traced scalar formula copies.
        for probe,hit in ((-12,2212),(12,2112)):
            selected=[r for r in rows if r[2]==probe]
            ei=jnp.asarray([r[3] for r in selected if not r[5]])
            qi=jnp.asarray([r[4] for r in selected if not r[5]])
            et=jnp.asarray([r[3] for r in selected if r[5]])
            vals=ibd.strumia_vissani_native_dq2(pars,ei,qi,probe=probe,hit=hit,constants=const,phase_space=ps)
            tots=jax.vmap(lambda e:ibd.strumia_vissani_integral(pars,e,probe=probe,hit=hit,constants=const,phase_space=ps,order=order))(et)
            vi=ti=0
            for r in selected:
                if r[5]:values.append(tots[ti]);ti+=1
                else:values.append(vals[vi]);vi+=1
        return jnp.stack(values)
    vector=jnp.asarray([p[k] for k in ibd.KEYS]);fn=jax.jit(predict)
    actual=np.asarray(fn(vector));reference=np.asarray([r['value'] for r in base[1:]])
    point=np.array([not r[5] for r in rows]);total=~point
    np.testing.assert_allclose(actual[point],reference[point],rtol=2e-11,atol=1e-28)
    np.testing.assert_allclose(actual[total],reference[total],rtol=1e-7,atol=1e-28)
    refined=np.asarray(jax.jit(lambda v:predict(v,128))(vector))
    np.testing.assert_allclose(actual,refined,rtol=2e-8,atol=1e-28)
    jacobian=np.asarray(jax.jit(jax.jacfwd(predict))(vector))
    stronger_jacobian=np.asarray(jax.jit(jax.jacfwd(lambda v:predict(v,128)))(vector))
    scale=np.maximum(abs(reference),1e-24)
    refinement_gradient=float(np.max(abs(jacobian-stronger_jacobian)/scale[:,None]))
    assert refinement_gradient<2e-6
    checks=[]
    for i,key in enumerate(ibd.KEYS):
        for step_scale in (5e-5,1.25e-5):
            step=step_scale*max(abs(p[key]),.1);both=[]
            for sign in (-1,1):
                changed=native(MODEL,rows,{key:p[key]+sign*step})
                assert changed[0]['registry'][key]['value']==p[key]+sign*step
                values=np.asarray([r['value'] for r in changed[1:]])
                prediction=np.asarray(fn(vector.at[i].add(sign*step)))
                np.testing.assert_allclose(prediction[point],values[point],rtol=2e-11,atol=1e-28)
                np.testing.assert_allclose(prediction[total],values[total],rtol=1e-7,atol=1e-28)
                both.append(values)
            fd=(both[1]-both[0])/(2*step)
            error=float(np.max(abs(fd-jacobian[:,i])/scale))
            assert error<3e-6,(key,error)
            checks.append(dict(key=key,step=step,max_derivative_error_over_nominal=error))
            atomic_json(out/'xml-progress.json',dict(completed=checks))
    inactive=[]
    for key,value in [('FermiConstant',2e-5),('FineStructureConstant',.01)]:
        changed=native(MODEL,rows,{key:value})
        np.testing.assert_array_equal([r['value'] for r in changed[1:]],reference)
        inactive.append(dict(key=key,value=value,state='source_unread_and_native_override_inactive'))
    summary=dict(state='passed',profile='G21_11a_00_000 direct StrumiaVissani Default',
        active_XML_parameters=list(ibd.KEYS),point_count=int(point.sum()),native_total_count=int(total.sum()),
        max_point_relative_error=float(np.max(abs(actual[point]-reference[point])/scale[point])),
        max_native_total_relative_error=float(np.max(abs(actual[total]-reference[total])/scale[total])),
        value_refinement_max_relative=float(np.max(abs(actual-refined)/scale)),
        gradient_refinement_max_over_nominal=refinement_gradient,xml_checks=checks,inactive_checks=inactive,
        parameters=p,constants=meta['constants'],phase_space=ps._asdict(),
        identity_hash=native.identity_hash,timing=dict(elapsed_s=time.monotonic()-started,new_native_configs=native.calls,
        reused_native_configs=native.cached,native_seconds=native.native_seconds),
        full_P17_complete=False,full_tune_complete=False,
        caveats=['Raw native XSec checks beam energy but not Q2 support; projections use separate bounds.',
                 'Fixed quadrature order needs refinement for new parameter or energy domains.',
                 'At exact thresholds/cutoffs and coincident limits two-sided derivatives are unqualified.'])
    atomic_json(out/'fixtures.json',dict(meta=meta,rows=rows,native=reference.tolist()))
    atomic_json(out/'summary.json',summary)
    atomic_json(out/'processing-identity.json',{str(p.relative_to(ROOT)):sha(p) for p in
        [Path(__file__),ROOT/'scripts/direct_native_campaign.py',ROOT/'src/genie_diff_scanner/models/ibd.py',ROOT/'src/genie_diff_scanner/models/free_weak.py']})
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    print('Waiting for exclusive heavy-compute slot for IBD validation',flush=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print('IBD validation owns heavy-compute slot',flush=True)
        main()
