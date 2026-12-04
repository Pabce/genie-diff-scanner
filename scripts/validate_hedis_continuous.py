#!/usr/bin/env python3
"""Validate the explicit full-precision observer profile, separate from native_text6."""
import argparse,fcntl,gzip,json,threading
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.assets import lhagrid
from genie_diff_scanner.models import hedis_lo as he,hedis_lo_xsec as density
from genie_diff_scanner.core import Target
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import sha
ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--native',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    native_dir=args.native.resolve();summary=json.loads((native_dir/'summary.json').read_text());header=summary['header']
    assert 'observer_full_precision_SF_serialization' in header['adapter_profile']
    for file,digest in summary['table_hashes'].items():assert sha(file)==digest,file
    for path in (native_dir/'cache').glob('*.json'):
        receipt=json.loads(path.read_text());archive=path.with_suffix('.json.gz')
        assert sha(archive)==receipt['output_sha256']
        payload=json.loads(gzip.decompress(archive.read_bytes()))
        if len(payload)==361:break
    else:raise ValueError('Expected360-row native request')
    acquisition=json.loads((ROOT/'audit/full-port-execution-2026-10-31/hedis/source-plan-v1/cteq6-acquisition.json').read_text())
    member=next(r for r in acquisition['files'] if r['path'].endswith('.dat'))
    grid=lhagrid.prepare(lhagrid.load(member['path'],expected_sha256=member['sha256'],force_positive=1,interpolator='logcubic'))
    channels=tuple(c for probe in (12,-12) for hit in (2212,2112) for current in ('CC','NC') for c in he.channels(current,probe,hit))
    parameters={key:float(header['registry'][key]['value']) for key in he.KEYS}
    expected=[]
    for c in channels:
        name='QrkSF_LO_'+('nu_' if c.probe>0 else 'nubar_')+c.current.lower()+'_'+('p_' if c.hit==2212 else 'n_')+f'iq{c.initial}'+('sea_' if c.sea else 'val_')+f'fq{c.final}.dat'
        data=np.fromstring((Path(header['table_directory'])/name).read_text(),sep=' ')
        assert data.size==3*16*16
        expected.append(data.reshape(3,16,16).transpose(1,2,0))
    expected=np.array(expected)
    sources={str(p):sha(p) for p in (Path(__file__),ROOT/'src/genie_diff_scanner/models/hedis_lo.py',ROOT/'src/genie_diff_scanner/assets/lhagrid.py',ROOT/'src/genie_diff_scanner/models/hedis_lo_xsec.py',ROOT/'src/genie_diff_scanner/models/inelastic_phase_space.py',native_dir/'summary.json')}
    atomic_json(out/'identity.json',sources)
    build=jax.jit(lambda p:he.structure_tables(p,grid,channels,serialization='continuous'))
    print('Build pure continuous HEDIS120channel tables',flush=True)
    continuous=build(parameters);actual=np.asarray(continuous.values)
    assert bool(continuous.defined)
    np.testing.assert_allclose(continuous.x,header['x_knots'],rtol=2e-14,atol=0)
    np.testing.assert_allclose(continuous.q2,header['q2_knots'],rtol=2e-14,atol=0)
    rounded=jax.jit(lambda p:he.structure_tables(p,grid,channels,serialization='native_text6'))(parameters)
    literal=np.asarray(rounded.values);scale=np.maximum(np.max(abs(expected),axis=(1,2),keepdims=True),1e-15)
    error=float(np.max(abs(literal-expected)/scale));unrounded=float(np.max(abs(actual-expected)/scale))
    arrays=out/'table-values.npz';np.savez_compressed(arrays,native=expected,continuous=actual,native_text6=literal)
    atomic_json(out/'table-check.json',{'literal_max_scaled':error,'continuous_max_scaled':unrounded,'cells':expected.size,'array_sha256':sha(arrays)})
    # Floating-point subtraction conditioning, not a changed relative gate.
    # V=C(A-B), S=C*B for its positive-initial sea partner, including signed F3.
    allowance=np.zeros_like(expected);condition=np.ones_like(expected)
    for ci,c in enumerate(channels):
        if c.sea:continue
        si=channels.index(c._replace(sea=True))
        operands=abs(expected[ci]+expected[si])+abs(expected[si])
        allowance[ci]=64*np.finfo(float).eps*operands
        condition[ci]=operands/np.maximum(abs(expected[ci]),1e-300)
    residual=abs(actual-expected);budget=3e-12*scale+allowance
    well_conditioned=condition<=100
    conditioning=dict(relative_gate=3e-12,epsilon_factor=64,
        maximum_budget_fraction=float(np.max(residual/budget)),
        maximum_condition=float(np.max(condition)),
        maximum_well_conditioned_scaled=float(np.max((residual/scale)[well_conditioned])),
        raw_excess_cells=int(np.count_nonzero(residual>3e-12*scale)),
        scope='Valence table cells only: empirical conservative roundoff allowance from native positive-initial sea partner, not rigorous libm/PDF error bound; ordinary relative gate unchanged.')
    atomic_json(out/'subtraction-conditioning.json',conditioning)
    assert np.all(residual<=budget),conditioning
    # This observer preserves full precision; the ordinary text6 difference is reported. For each of120
    # channels, the oracle sampled the same three coordinates.
    x=np.array([.001,.1,.6]);q2=np.array([3.,200.,3000.])
    values=np.asarray(jax.jit(he.evaluate_tables)(continuous,x,q2)).transpose(1,0,2)
    target=np.array([row['sf'] for row in payload[1:]]).reshape(120,3,3)
    denominator=np.maximum(np.max(abs(target),axis=(1,2),keepdims=True),1e-15)
    interpolation_error=float(np.max(abs(values-target)/denominator))
    assert interpolation_error<3e-12,interpolation_error
    measure_errors=[]
    for row,point in zip(payload[1:],summary['rows']):
        if row['value_xq2']>0:
            expected_xy=row['value_xq2']*2*row['nucleon_mass']*point[4]*point[5]
            measure_errors.append(abs(row['value_xy']/expected_xy-1))
    assert max(measure_errors)<2e-14
    # Reuse the exact serialized tables, but independently compare the full
    # stationary contraction, propagator, support and nuclear multiplicity.
    all_parameters={**parameters,'Xsec-Wmin':float(header['registry']['Xsec-Wmin']['value'])}
    mass_terms=str(header['registry']['Mass-Terms']['value']).lower() in ('true','1')
    predictions=[]
    for index,c in enumerate(channels):
        rows=payload[1+3*index:1+3*(index+1)]
        lm=rows[0]['lepton_mass'];opts=dict(target=Target(1000010020,2,1),lepton_mass=lm,channel_index=index,mass_terms=mass_terms,fermi_constant=header['gf'])
        fn=jax.jit(lambda x,q:density.from_tables(all_parameters,continuous,c,1e4,x,q,**opts))
        predictions.extend(np.asarray(fn(x,q2)).tolist())
    expected_density=np.asarray([r['value_xq2'] for r in payload[1:]])
    predictions=np.asarray(predictions);density_error=float(np.max(abs(predictions-expected_density)/np.maximum(abs(expected_density),1e-30)))
    assert density_error<5e-12,density_error
    assert not np.any((predictions==0)!=(expected_density==0))
    import subprocess,sys
    tests=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_hedis_lo_xsec.py'],cwd=ROOT,capture_output=True,text=True)
    (out/'tests.stdout').write_text(tests.stdout);(out/'tests.stderr').write_text(tests.stderr);assert tests.returncode==0,tests.stdout
    atomic_json(out/'density-check.json',dict(passed=True,points=360,positive=int(np.count_nonzero(predictions)),max_relative=density_error,parameters=all_parameters,mass_terms=mass_terms,tests=tests.stdout))
    assert sources=={path:sha(path) for path in sources}
    atomic_json(out/'summary.json',dict(passed=True,channels=len(channels),table_cells=int(expected.size),native_text6_vs_continuous_max_scaled=error,continuous_max_scaled=unrounded,
        density_points=360,density_max_relative=density_error,interpolation_max_scaled=interpolation_error,native_measure_max_relative=max(measure_errors),
        sources=sources,table_array_sha256=sha(arrays),native_calls=0,subtraction_conditioning=conditioning,
        scope='Explicit full-precision native observer, Rho!=0 LO16x16 cteq6 channel tables and stationary density only. Separate from native_text6. XML gradients, thresholds1..3, support boundaries, integrals, standalone and tune closure remain unqualified.'))
    print('HEDIS continuous table/density comparison passed',unrounded,interpolation_error,density_error,flush=True)


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(15):print('HEDIS tables waiting/running; native inputs already checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('HEDIS tables waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
    finally:stop.set()
