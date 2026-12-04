#!/usr/bin/env python3
"""Stationary nuclear MK channel/flavor/target value-domain checks.

Each case checkpoints its independent native rules and pure rules separately.
This value-only campaign does not expand the XML or geometry derivative scope.
"""
import argparse
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_mk as mk, res_nuclear as n, res_nuclear_mk_integrals as ni
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign, sha, digest
from qualify_res_nuclear_xsec import inputs, source_closure
from validate_res_nuclear_xsec import ROOT, sources
from validate_res_nuclear import GENIE
from validate_res_nuclear_mk_integrals import progress
from res_mk_validation_lock import heavy


def cases():
    result = []
    for channel in range(1, 15):
        local = (channel - 1) % 7
        flavor = (12, 14, 16, 12, 14, 16, 14)[local]
        probe = flavor if channel <= 7 else -flavor
        current, hit = mk.channel_info(channel, probe)
        a, z = {12: (12, 6), 14: (40, 18), 16: (13, 6)}[flavor]
        result.append(dict(channel=channel, probe=probe, current=current, hit=hit,
                           a=a, z=z, energy=5., profile='native_total' if current == 'CC' else 'supported_integral'))
    for channel, probe in ((3, 16), (10, -16)):
        result.append(dict(channel=channel, probe=probe, current='CC', hit=mk.HITS[channel-1],
                           a=12, z=6, energy=2., profile='native_total'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pilot', action='store_true', help='Two tau CC cases, one anti-NC case and two subthreshold zeros')
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    source = {**sources(), str(Path(__file__).relative_to(ROOT)): sha(Path(__file__)),
              'scripts/validate_res_nuclear_mk_integrals.py': sha(ROOT/'scripts/validate_res_nuclear_mk_integrals.py')}
    for name in ('res_nuclear_mk_integrals', 'res_nuclear_integrals', 'res_mk_integrals', 'res_mk_panels'):
        path = 'src/genie_diff_scanner/models/' + name + '.py'; source[path] = sha(ROOT/path)
    paths = source_closure() + [ROOT/'reference/res_nuclear_mk_integrals.cxx',
        ROOT/'out/reference/res-nuclear-mk-integrals-build-command.json',
        GENIE/'src/Physics/Resonance/XSection/SPPXSec.cxx', GENIE/'src/Physics/Resonance/XSection/SPPXSecWithCache.cxx']
    native = DirectCampaign(out, ROOT/'out/reference/res_nuclear_mk_integrals', paths,
        genie=GENIE, timeout=600, native_profile='stationary_WithPauliBlock_MK_deterministic_native_3D_density_quadrature')
    matrix = cases(); orders = [(24,32,32), (40,48,48)]
    settings = {'FermiMomentumTable':'SuSA', 'RFG-UseParametrization':0, 'Wcut':1.7, 'MK-WMax':1.55}
    gates = dict(native_relative=2e-8, value_refinement=2e-6)
    signature = digest(dict(source=source, native=native.identity_hash, cases=matrix, orders=orders, settings=settings, gates=gates))
    checkpoint = out/'progress.json'
    saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature, cases={})
    assert saved['signature'] == signature
    for index, case in enumerate(matrix):
        if args.pilot and index not in (2,9,13,14,15): continue
        record = saved['cases'].setdefault(str(index), dict(case=case, rules=[]))
        if 'checks' in record: continue
        rows = [[case['a'], case['z'], case['hit'], case['probe'], int(case['current']=='NC'),
                 case['channel'], case['energy'], *order, 6 if case['profile']=='native_total' else 7] for order in orders]
        with heavy(f'nuclear MK domain native case{index+1}/{len(matrix)}'):
            data = native('MK', rows, settings)
        meta = data[0]
        assert meta['table_name']=='SuSA' and meta['resolved_controls']=={'RFG-UseParametrization':False,'UsePauliBlockingForRES':True}
        assert all(r['finite'] and r['valid_process'] for r in data[1:])
        parameters, constants, extra = inputs('MK', meta)
        table = {int(k): jnp.asarray(v) for k,v in meta['table'].items()}
        spec = n.NuclearSpec('MK', case['a'], case['z'], case['hit'], 'WQ2ctp')
        method = getattr(ni, case['profile'])
        atomic_json(out/f'case-{index}-fixture.json', dict(case=case, rows=rows, native=data,
                    parameters=parameters, constants=constants._asdict(), extra=extra))
        for order, ref in zip(orders, data[1:]):
            if any(r['order']==list(order) for r in record['rules']): continue
            def fn(e):
                return method(parameters[case['current']], e, spec=spec, channel=case['channel'],
                    probe=case['probe'], constants=constants, table=table, integrator_wcut=1.7,
                    w_order=order[0], q_order=order[1], pion_order=order[2], **extra).value
            with heavy(f'nuclear MK domain pure case{index+1}/{len(matrix)} rule{order}'):
                with progress(f'domain case{index+1} rule{order}'):
                    value = float(jax.jit(fn)(case['energy']))
                atomic_json(out/f'case-{index}-latest.json', dict(order=order, value=value if np.isfinite(value) else None, native=ref['value']))
                assert np.isfinite(value)
                error = abs(value-ref['value'])/max(abs(ref['value']),1e-25)
                assert error < gates['native_relative'], (case, order, error)
                record['rules'].append(dict(order=order, value=value, native=ref['value'], native_relative=error))
                atomic_json(checkpoint, saved); jax.clear_caches()
                print(f'Nuclear MK domain {index+1}/{len(matrix)} rule{order}: {value:.12g}, native {error:.3g}', flush=True)
        coarse, fine = record['rules']; scale = max(abs(fine['value']),1e-25)
        record['checks'] = dict(native_relative=max(r['native_relative'] for r in record['rules']),
                               value_refinement=abs(fine['value']-coarse['value'])/scale)
        atomic_json(checkpoint, saved)
        assert record['checks']['value_refinement'] < gates['value_refinement'], (case, record)
    atomic_json(out/('pilot-summary.json' if args.pilot else 'summary.json'), dict(state='passed', pilot_only=args.pilot,
        source_hashes=source, native_identity_hash=native.identity_hash, orders=orders, gates=gates, cases=saved['cases'],
        scope='Stationary WithPauliBlock MK value-only matrix: E5 fourteen SPP channels across all six probes and C12/Ar40/C13, plus E2 tau CC zeros. CC fresh-total and NC supported-density measures remain distinct. No additional derivative or adaptive-total qualification.'))


if __name__ == '__main__': main()
