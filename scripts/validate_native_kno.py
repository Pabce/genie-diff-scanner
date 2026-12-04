#!/usr/bin/env python3
"""Checkpointed tests of the unchanged native KNO method and compatibility guard."""
import argparse,json,time,subprocess
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.observables import c12
from genie_diff_scanner.models import dis_em
from genie_diff_scanner.inference.fit_spec import FitSpec,Coordinate
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints
from benchmark_xml_fit import digest,save

ROOT=Path(__file__).resolve().parents[1]
NAMES=tuple(f'KNO-{q}-{s}' for s in ('vp','vn') for q in ('Alpha','Beta','LevyC'))+tuple(f'DIS-HMultWgt-{s}-EM-m{m}' for s in ('vp','vn') for m in (2,3))+('Wcut',)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--fit',type=Path);ap.add_argument('--steps',help='Comma-separated accepted checkpoints')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    native_path=ROOT/'audit/nuclear-c12-2026-10-29/nuclear/identity.json';native=json.loads(native_path.read_text())
    for path,sha in native['native'].items():
        if digest(path)!=sha:raise ValueError('Native runtime changed: '+path)
    binary=ROOT/'out/reference/kno_domain'
    bound=FitSpec(tuple(Coordinate(n) for n in NAMES)).bind();guard=NativeKNOConstraints(bound)
    def point(overrides):return np.array([overrides.get(n,x)-x for n,x in zip(NAMES,bound.centers)])
    cases=[]
    if a.fit:
        fit_id=json.loads((a.fit/'identity.json').read_text());history=json.loads((a.fit/'history.json').read_text())
        wanted=set(map(int,a.steps.split(','))) if a.steps else {history[-1]['step']}
        for row in history:
            if row['step'] in wanted:
                overrides={c['name']:x for c,x in zip(fit_id['spec']['free'],row['theta'])}
                cases.append((f'step-{row["step"]:04d}',point(overrides),True))
        if len(cases)!=len(wanted):raise ValueError('Missing requested checkpoints')
    else:
        old=json.loads((ROOT/'audit/moving-cut-2026-10-30/fit-v3/summary.json').read_text())['parameters']
        cases=[('nominal',np.zeros(len(NAMES)),True),('previous-broken-endpoint',point(old),False)]
        # Exact feasibility planes with alpha and/or beta varied independently.
        for name,patch in [('neutron-boundary',{'KNO-Beta-vn':.50}),
                           ('proton-boundary',{'KNO-Alpha-vp':-1.}),
                           ('larger-levy',{'KNO-LevyC-vn':10.,'KNO-Beta-vn':.5}),
                           ('negative-beta',{'KNO-Alpha-vn':2.,'KNO-Beta-vn':-.4}),
                           ('extended-cut',{'Wcut':3.4,'KNO-Alpha-vn':2.,'KNO-Beta-vn':-.4})]:
            cases.append((name,guard.project(point(patch)),True))
        # Project only beta, matching the current fit's active neutron direction.
        spec=FitSpec((Coordinate('KNO-Beta-vn'),));beta_guard=NativeKNOConstraints(spec.bind())
        beta=beta_guard.project(np.array([.5-1.42]))[0]+1.42
        cases.append(('fit-beta-boundary',point({'KNO-Beta-vn':beta}),True))
    identity=dict(native_identity_sha256=digest(native_path),binary_sha256=digest(binary),
                  oracle_source_sha256=digest(ROOT/'reference/kno_domain.cxx'),driver_sha256=digest(__file__),
                  guard_source_sha256=digest(ROOT/'src/genie_diff_scanner/inference/native_kno.py'),policy=guard.receipt(),
                  fit_identity_sha256=digest(a.fit/'identity.json') if a.fit else None,
                  cases=[dict(name=n,z=z.tolist(),expected_compatible=e) for n,z,e in cases])
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Validation identity mismatch')
    save(ip,identity)
    def expected(p,ws,species):
        return jax.vmap(lambda w,n:jnp.where(w<p.inelastic.common.wcut,
            dis_em.multiplicity_suppression(p.inelastic.dis,p.inelastic.common,w,n),1.))(ws,species)
    evaluate=jax.jit(expected);reports=[]
    for name,z,should_pass in cases:
        receipt=a.out/(name+'.receipt.json');result=a.out/(name+'.jsonl');inp=a.out/(name+'.txt')
        p=bound.unpack(z);c=p.inelastic.common;status=guard.check(z)
        if should_pass and not status['passed']:raise RuntimeError(name+' guard failed: '+str(status))
        if receipt.exists():
            rec=json.loads(receipt.read_text())
            if digest(result)!=rec['output_sha256']:raise ValueError('Native checkpoint changed')
            reports.append(rec);print('Reuse',name,flush=True);continue
        top=max(3.,float(c.wcut)+.1)
        thresholds=float(c.neutron_mass)+np.arange(2,18)*float(c.charged_pion_mass)
        thresholds=thresholds[thresholds<=top]
        ws=np.unique(np.r_[np.linspace(float(c.neutron_mass+c.charged_pion_mass)+.001,top,501),
                            np.linspace(float(c.neutron_mass+c.charged_pion_mass)+.001,float(c.wcut)+.1,300),
                            thresholds-1e-9,thresholds+1e-9])
        points=np.array([(w,n) for w in ws for n in (0,1)])
        inp.write_text(''.join(f'{w:.17g} {int(n)}\n' for w,n in points))
        cmd=[str(binary),str(inp),str(result)]+[f'{n}={v:.17g}' for n,v in zip(NAMES,bound.physical(z))]
        if result.exists():result.rename(result.with_suffix(f'.partial-{time.time_ns()}'))
        start=time.monotonic();print('Native KNO start',name,len(points),'points',flush=True)
        with (a.out/(name+'.log')).open('w') as log:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            while True:
                try:code=proc.wait(timeout=15);break
                except subprocess.TimeoutExpired:print(name,'running',round(time.monotonic()-start),'s',flush=True)
        if code:raise RuntimeError('Native validation process failed; retain partial output')
        rows=[json.loads(line) for line in result.read_text().splitlines()]
        if len(rows)!=len(points):raise RuntimeError('Incomplete native output')
        finite=all(r['finite'] and r['integral'] is not None and r['integral']>0 for r in rows)
        actual=np.array([r['integral'] if r['integral'] is not None else np.nan for r in rows])
        prediction=np.asarray(evaluate(p,jnp.asarray(points[:,0]),jnp.asarray(points[:,1],dtype=bool)))
        difference=float(np.max(abs(actual-prediction))) if finite else None
        passed=finite and difference<1e-9 if should_pass else not status['passed'] and not finite
        rec=dict(name=name,command=cmd,guard=status,expected_compatible=should_pass,native_finite=finite,
                 max_absolute_difference=difference,passed=bool(passed),points=len(points),
                 seconds=time.monotonic()-start,input_sha256=digest(inp),output_sha256=digest(result))
        save(receipt,rec);reports.append(rec);save(a.out/'summary.json',reports)
        print(name,'finite=',finite,'max difference=',difference,'pass=',passed,flush=True)
    save(a.out/'summary.json',reports)
    if not all(r['passed'] for r in reports):raise RuntimeError('Native compatibility validation failed')


if __name__=='__main__':main()
