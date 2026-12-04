#!/usr/bin/env python3
"""Bounded FM coherent native-adaptive and pure-rule pilot; not qualification."""
from pathlib import Path
import argparse, json, time
from direct_native_campaign import DirectCampaign, sha
from validate_coherent_bs_fm import NATIVE_SOURCES, inputs
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json

ROOT = Path(__file__).resolve().parents[1]
GENIE = Path('/Users/pbarham/opt/genie-dev')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--current', choices=['NC','CC'], default='NC')
    parser.add_argument('--response', type=int, choices=[0,1], default=1)
    parser.add_argument('--orders', nargs='+', type=int, default=[4,6,8])
    parser.add_argument('--tolerance', type=float, default=1e-4)
    parser.add_argument('--cap', type=int, default=400000)
    args = parser.parse_args(); out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    paths = [Path(__file__), ROOT/'scripts/validate_coherent_bs_fm.py',
             ROOT/'reference/coherent_bs_fm_integrals.cxx', ROOT/'reference/catalogue_json.h',
             ROOT/'out/reference/coherent-bs-fm-integrals-build-command.json',
             ROOT/'out/reference/coherent_bs_fm_integrals',
             ROOT/'audit/full-port-execution-2026-10-31/coherent-bs/source/pion-inputs.json']
    paths += [ROOT/'src/genie_diff_scanner/models'/p for p in ('coherent_bs_fm.py','coherent_bs_fm_integrals.py',
              'coherent_bs.py','coherent_bs_integrals.py','coherent_rs.py','mec_map_roots.py')]
    paths += [GENIE/'src'/p for p in NATIVE_SOURCES]
    sources = {str(p):sha(p) for p in paths}
    identity = dict(sources=sources,current=args.current,response=args.response,orders=args.orders,
                    tolerance=args.tolerance,cap=args.cap,energy=3.,target=1000060120,probe=14,
                    comparison_gate=3e-4,value_refinement_gate=3e-4,gradient_refinement_gate=1e-3,
                    scope='Unqualified FM coherent total pilot with explicit signed-native response measure')
    identity_path = out/'processing-identity.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity
    atomic_json(identity_path,identity)
    data = json.loads(paths[6].read_text())
    native_path = out/'native.json'
    with Slot():
        import jax
        jax.config.update('jax_enable_x64',True)
        import jax.numpy as jnp
        from genie_diff_scanner.models import coherent_bs_fm_integrals as model
        native = DirectCampaign(out,paths[5],paths[2:5]+[GENIE/'src'/p for p in NATIVE_SOURCES],
            genie=GENIE,timeout=180,
            native_profile='FM_Q2_y_t_bounded_support_adaptive;literal_native_density;explicit_signed_values;NEval_and_cap;not_default_Integral')
        assert sources == {str(p):sha(p) for p in paths}
        if native_path.exists():
            saved = json.loads(native_path.read_text()); raw = native('BergerSehgalFM',saved['rows'],saved['overrides'])
            assert saved['raw'] == raw
        else:
            rows = [[1000060120,14,int(args.current=='CC'),3.,args.tolerance,args.cap,3]]
            overrides = {'model::COH-UseRSPionXSec':args.response}
            print('FM native adaptive pilot',args.current,args.response,args.tolerance,args.cap,flush=True)
            raw = native('BergerSehgalFM',rows,overrides)
            atomic_json(native_path,dict(rows=rows,overrides=overrides,raw=raw))
    header, expected = raw
    assert header['registry']['COH-UseRSPionXSec']['value'] == bool(args.response)
    records = []
    for order in args.orders:
        path = out/f'rule-{order}.json'
        if path.exists():
            records.append(json.loads(path.read_text())); print('Resume FM pure rule',order,flush=True); continue
        with Slot():
            assert sources == {str(p):sha(p) for p in paths}
            p,c,fit,table = inputs(header,data)
            for key in ('COH-Q2-max','COH-t-max'):
                p['integrator::'+key] = jnp.asarray(header['integrator_registry'][key]['value'],dtype=jnp.float64)
            options = dict(mass_number=12,target_mass=expected['target_mass'],lepton_mass=expected['lepton_mass'],
                current=args.current,use_rs_pion_xsec=bool(args.response),fit=fit,nucleus_table=table,constants=c,
                t_order=order,y_order=order,q_order=order,signed_native_compatibility=True)
            print('FM pure total and five-coordinate gradient',args.current,args.response,order,flush=True)
            fn = lambda pp:model.integral(pp,3.,**options).value
            start = time.monotonic()
            value, gradient = jax.jit(lambda pp:(fn(pp),jax.jacfwd(fn)(pp)))(p)
            record = dict(order=order,value=float(value),gradient={k:float(v) for k,v in gradient.items()},
                parameters={k:float(v) for k,v in p.items()},seconds=time.monotonic()-start)
            record['native_relative_error'] = abs(record['value']-expected['value'])/abs(expected['value'])
            atomic_json(path,record); records.append(record)
            print('FM rule checkpoint',order,record['value'],record['native_relative_error'],record['seconds'],flush=True)
            jax.clear_caches()
    coarse,fine = records[-2:]
    # A reused rule retains its historical comparison in its immutable
    # receipt. Recompute comparisons against this campaign's native result.
    native_errors = [abs(r['value']-expected['value'])/abs(expected['value']) for r in records]
    value_refinement = abs(fine['value']-coarse['value'])/abs(fine['value'])
    gradient_refinement = max(abs(fine['gradient'][k]-coarse['gradient'][k])*max(abs(fine['parameters'][k]),.1)/abs(fine['value']) for k in fine['gradient'])
    passed = (expected['status']==0 and native_errors[-1]<identity['comparison_gate']
              and value_refinement<identity['value_refinement_gate'] and gradient_refinement<identity['gradient_refinement_gate'])
    assert sources == {str(p):sha(p) for p in paths}
    atomic_json(out/'summary.json',dict(passed=passed,qualified=False,identity=identity,records=records,
        native=expected,current_native_relative_errors=native_errors,
        value_refinement=value_refinement,gradient_refinement=gradient_refinement,
        seconds=time.monotonic()-started,scope='Bounded pilot only; fresh XML derivatives, independent native refinement and standalone still pending'))
    print('FM total pilot result',passed,value_refinement,gradient_refinement,flush=True)

if __name__ == '__main__':
    main()
