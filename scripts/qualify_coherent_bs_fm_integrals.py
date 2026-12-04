#!/usr/bin/env python3
"""Five live XML controls of bounded FM coherent totals, two native FD steps."""
from pathlib import Path
import argparse, json, time
from direct_native_campaign import sha
from validate_coherent_bs_fm_gauss import campaign
from validate_coherent_bs_fm import inputs
from validate_coherent_rs import reuse_native
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--projection',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); projection=args.projection.resolve(); out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic(); report=json.loads((projection/'summary.json').read_text());assert report['passed']
    cases=report['reports'];assert len(cases)==4
    files=[Path(__file__),ROOT/'scripts/validate_coherent_bs_fm_gauss.py',ROOT/'scripts/validate_coherent_bs_fm.py',
           ROOT/'reference/coherent_bs_fm_gauss.cxx',projection/'summary.json',
           ROOT/'audit/full-port-execution-2026-10-31/coherent-bs/source/pion-inputs.json']
    files += [ROOT/'src/genie_diff_scanner/models'/p for p in ('coherent_bs_fm.py','coherent_bs_fm_integrals.py','coherent_bs.py','coherent_bs_integrals.py','coherent_rs.py','mec_map_roots.py')]
    files += [Path(c['pure_path']) for c in cases]
    sources={str(p):sha(p) for p in files}
    processing=dict(sources=sources,fractions=[2e-4,5e-5],value_gate=3e-10,fd_gate=2e-5,
                    scope='E3 C12 numu CC/NC, both pion responses, five continuous XML coordinates; fixed rule16')
    ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==processing
    atomic_json(ip,processing);data=json.loads(files[5].read_text())
    with Slot():
        import jax
        jax.config.update('jax_enable_x64',True)
        import jax.numpy as jnp
        import numpy as np
        from genie_diff_scanner.models import coherent_bs_fm_integrals as model
        native=campaign(out);reuse_native(native,projection)
    checks=[];inactive=[]
    for rs in (False,True):
        group=[c for c in cases if c['response']==int(rs)];assert len(group)==2
        functions=[];rows=[];saved=[]
        for case in group:
            pure=json.loads(Path(case['pure_path']).read_text());saved.append(pure)
            header=case['native'][0];metadata=case['native'][1]
            p,c,fit,table=inputs(header,data)
            for key in model.PARAMETER_KEYS[-2:]:p[key]=jnp.asarray(pure['parameters'][key],dtype=jnp.float64)
            options=dict(mass_number=12,target_mass=metadata['target_mass'],lepton_mass=metadata['lepton_mass'],
                current=case['current'],use_rs_pion_xsec=rs,fit=fit,nucleus_table=table,constants=c,
                t_order=pure['order'],y_order=pure['order'],q_order=pure['order'],signed_native_compatibility=True)
            functions.append(jax.jit(lambda pp,options=options:model.integral(pp,3.,**options).value))
            rows.append(case['rows'][0])
        assert saved[0]['parameters']==saved[1]['parameters']
        nominal=np.asarray([c['value'] for c in saved]);ad={k:np.asarray([c['gradient'][k] for c in saved]) for k in model.PARAMETER_KEYS}
        for key in model.PARAMETER_KEYS:
            checkpoint=out/f'response-{int(rs)}-{key.replace("::","-")}.json'
            if checkpoint.exists():
                records=json.loads(checkpoint.read_text());assert all(max(r['scaled_error'])<processing['fd_gate'] for r in records)
                checks.extend(records);print('Resume FM total XML',rs,key,flush=True);continue
            records=[]
            with Slot():
                assert sources=={str(q):sha(q) for q in files}
                for fraction in processing['fractions']:
                    step=fraction*max(abs(float(p[key])),.1);pair=[]
                    for sign in (-1,1):
                        value=float(p[key])+sign*step;pp=dict(p);pp[key]=jnp.asarray(value,dtype=jnp.float64)
                        overrides={'model::COH-UseRSPionXSec':int(rs),(key if key.startswith('integrator::') else 'model::'+key):value}
                        raw=native('BergerSehgalFM',rows,overrides)
                        registry='integrator_registry' if key.startswith('integrator::') else 'registry';name=key.split('::')[-1]
                        assert raw[0][registry][name]['value']==value
                        actual=np.asarray([float(fn(pp)) for fn in functions]);expected=np.asarray([r['value'] for r in raw[1:]])
                        atomic_json(out/f'response-{int(rs)}-fd-{key.replace("::","-")}-{fraction}-{sign}.json',
                            dict(parameters={k:float(v) for k,v in pp.items()},overrides=overrides,pure=actual.tolist(),native=expected.tolist(),metadata=raw[1:]))
                        np.testing.assert_allclose(actual,expected,rtol=processing['value_gate'],atol=1e-28);pair.append(expected)
                    fd=(pair[1]-pair[0])/(2*step);error=abs(fd-ad[key])*max(abs(float(p[key])),.1)/abs(nominal)
                    record=dict(response=rs,key=key,fraction=fraction,step=step,native_fd=fd.tolist(),ad=ad[key].tolist(),scaled_error=error.tolist())
                    records.append(record);atomic_json(out/f'response-{int(rs)}-progress-{key.replace("::","-")}.json',records)
                    print('FM total XML checkpoint',rs,key,fraction,error.tolist(),flush=True);assert max(error)<processing['fd_gate']
            atomic_json(checkpoint,records);checks.extend(records)
        with Slot():
            raw=native('BergerSehgalFM',rows,{'model::COH-UseRSPionXSec':int(rs),'integrator::COH-Q2-min':.4})
            assert raw[0]['integrator_registry']['COH-Q2-min']['value']==.4
            values=np.asarray([r['value'] for r in raw[1:]]);np.testing.assert_allclose(values,nominal,rtol=3e-10,atol=1e-28)
            inactive.append(dict(response=rs,key='integrator::COH-Q2-min',override=.4,values=values.tolist()))
            atomic_json(out/'inactive-controls.json',inactive);jax.clear_caches()
    assert len(checks)==20 and sources=={str(q):sha(q) for q in files}
    atomic_json(out/'summary.json',dict(passed=True,qualified=False,scope=processing['scope'],
        processing=processing,checks=checks,projection=report,inactive_controls=inactive,
        native_new=native.calls,native_reused=native.cached,seconds=time.monotonic()-start,
        remaining='Independent adaptive status/refinement for all four profiles, standalone and final seal'))
    print('FM total five-coordinate two-step native FD passed',flush=True)

if __name__=='__main__':main()
