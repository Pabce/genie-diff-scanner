#!/usr/bin/env python3
"""Check native KLV total-only tables and ROOT cubic interpolation without a surrogate."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models.ibd import oxygen_total

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    # Same native binary/source closure as the accepted SV campaign. The tables
    # below specify native source knot locations; values are actual native calls.
    original=json.loads((ROOT/'audit/full-port-execution-2026-10-31/ibd/qualification-v2/identity.json').read_text())
    sources=list(original['files'])
    native=DirectCampaign(out,ROOT/'out/reference/ibd',sources,genie=GENIE)
    started=time.monotonic();tables={};checks=[]
    common=np.array([.015,.0175,.020,.0225,.025,.0275,.030,.0325,.035,.0375,.040,.045,.050,.055,.060,.065,.070,.080,.090,.100])
    for probe,hit in ((12,2112),(-12,2212)):
        knots=common if probe==12 else np.concatenate(([.0114],common))
        rows=[[1000080160,hit,probe,float(e),1e-8,1] for e in knots]
        raw=native('KLVOxygenIBDPXSec',rows)
        assert not raw[0]['registry'],'Unexpected KLV XML dependency'
        values=np.array([r['value'] for r in raw[1:]])
        table=dict(knots_GeV=knots.tolist(),total_GeV_minus2=values.tolist(),probe=probe,
                   origin='native KLV source tabulation evaluated at its exact source knots',
                   attribution='GENIE Collaboration/Corey Reed; Kolbe, Langanke, Vogel, Phys.Rev.D66 013007 (2002)',
                   native_source_sha256=sha(GENIE/'src/Physics/InverseBetaDecay/XSection/KLVOxygenIBDPXSec.cxx'))
        tables[str(probe)]=table
        points=np.unique(np.concatenate((knots,(knots[:-1]+knots[1:])/2,
            knots[:-1]+.137*np.diff(knots),[.001,knots[0]-1e-8,knots[0]+1e-8,.10000001,.15])))
        testrows=[[1000080160,hit,probe,float(e),1e-8,1] for e in points]
        answer=native('KLVOxygenIBDPXSec',testrows)
        ref=np.array([r['value'] for r in answer[1:]])
        fn=jax.jit(lambda e:oxygen_total({},e,probe=probe,knots=jnp.asarray(knots),cross_sections=jnp.asarray(values)))
        actual=np.asarray(fn(jnp.asarray(points)))
        np.testing.assert_allclose(actual,ref,rtol=2e-10,atol=1e-30)
        interiors=(knots[:-1]+knots[1:])/2
        h=1e-7
        derivative_rows=[[1000080160,hit,probe,float(e+sign*h),1e-8,1] for e in interiors for sign in (-1,1)]
        derivative_native=native('KLVOxygenIBDPXSec',derivative_rows)
        deriv=np.array([r['value'] for r in derivative_native[1:]]).reshape(-1,2)
        fd=(deriv[:,1]-deriv[:,0])/(2*h)
        ad=np.asarray(jax.vmap(jax.grad(fn))(jnp.asarray(interiors)))
        np.testing.assert_allclose(ad,fd,rtol=2e-7,atol=1e-28)
        placeholder=native('KLVOxygenIBDPXSec',[[1000080160,hit,probe,.02,1e-5,0]])
        assert placeholder[1]['value']==1
        checks.append(dict(probe=probe,knots=len(knots),native_test_points=len(points),
            max_abs_value_error=float(np.max(abs(actual-ref))),
            max_scaled_value_error=float(np.max(abs(actual-ref)/np.maximum(abs(ref),1e-24))),
            derivative_points=len(interiors),native_density_disposition='constant_one_placeholder_not_ported_as_physics'))
        atomic_json(out/'progress.json',dict(completed=checks,tables=tables))
    atomic_json(out/'tables.json',tables)
    summary=dict(state='passed',model='KLVOxygenIBDPXSec/Default',current='CC',target=1000080160,
        active_XML_parameters=[],observable='total_only',units='GeV^-2 per O16 nucleus',
        native_tables='tables.json',checks=checks,identity_hash=native.identity_hash,
        timing=dict(elapsed_s=time.monotonic()-started,new_native_configs=native.calls,reused_native_configs=native.cached),
        full_P17_complete=False,full_tune_complete=False,
        caveats=['No ordinary differential cross section exists; native XSec returns placeholder one.',
                 'Native table endpoints are hard support edges; no two-sided derivative is claimed there.',
                 'Tabulation is an explicit fixed model asset, not a fitted emulator or XML parameter.'])
    atomic_json(out/'summary.json',summary)
    atomic_json(out/'processing-identity.json',{str(p.relative_to(ROOT)):sha(p) for p in
        [Path(__file__),ROOT/'src/genie_diff_scanner/models/ibd.py',ROOT/'src/genie_diff_scanner/numerics/cubic.py']})
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    print('Waiting for shared heavy-compute lock: oxygen IBD',flush=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);print('Oxygen IBD owns compute lock',flush=True);main()
