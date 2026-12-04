#!/usr/bin/env python3
"""Bounded weak empirical reweighting domain/refinement and native XML proof.

Native mode 3 is an explicitly separate scaled deterministic adaptive
integration of the unchanged native Tl/cosine integrand and MECXSec rectangle.
It does not change or qualify the default Fast/MISER numerical procedure.
"""
import argparse
import fcntl
import json
import math
import threading
import time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign, sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import mec_empirical_reweight as m
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

ROOT = Path(__file__).resolve().parents[1]
GENIE = Path('/Users/pbarham/opt/genie-dev')


class Slot:
    def __enter__(self):
        self.file = (ROOT/'out/full-port-heavy.lock').open('a+')
        self.stop = threading.Event()
        def progress():
            while not self.stop.wait(15):
                print('Empirical reweight waiting for shared compute slot', flush=True)
        threading.Thread(target=progress, daemon=True).start()
        print('Empirical reweight queued for shared compute slot', flush=True)
        fcntl.flock(self.file, fcntl.LOCK_EX); self.stop.set()
    def __exit__(self, *args):
        fcntl.flock(self.file, fcntl.LOCK_UN); self.file.close()
        time.sleep(2.)


def campaign(out):
    paths = [ROOT/'reference/mec_empirical_reweight.cxx', ROOT/'reference/catalogue_json.h',
             ROOT/'out/reference/mec-empirical-reweight-build-command.json']
    paths += [GENIE/'src'/p for p in ('Physics/Multinucleon/XSection/EmpiricalMECPXSec2015.cxx',
        'Physics/Multinucleon/XSection/MECXSec.cxx', 'Physics/Multinucleon/XSection/MECUtils.cxx',
        'Framework/Interaction/KPhaseSpace.cxx', 'Framework/Interaction/Interaction.cxx',
        'Framework/Interaction/InitialState.cxx', 'Framework/Utils/KineUtils.cxx',
        'Framework/Conventions/Constants.h', 'Framework/Conventions/Controls.h')]
    return DirectCampaign(out, ROOT/'out/reference/mec_empirical_reweight', paths, genie=GENIE,
                          timeout=180, native_profile='explicit_IntegrateForReweighting_true; stationary_cluster; optional_separate_adaptive_projection')


def native_rows(native, rows, parameters):
    overrides = {('integrator::' if k == 'NSV-Q3Max' else 'model::')+k: float(v)
                 for k,v in parameters.items()}
    result = native('EmpiricalReweight', rows, overrides)
    assert result[0]['registry']['IntegrateForReweighting']['value'] is True
    for key,value in parameters.items():
        reg = result[0]['integrator_registry' if key == 'NSV-Q3Max' else 'registry']
        assert reg[key]['value'] == float(value)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--xml', action='store_true')
    ap.add_argument('--energy', type=float, default=3.)
    ap.add_argument('--probe', type=int, default=14)
    ap.add_argument('--current', choices=('CC','NC'), default='CC')
    ap.add_argument('--q3max', type=float)
    args = ap.parse_args(); out=args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT/'src/genie_diff_scanner/models/mec_empirical_reweight.py',
               ROOT/'src/genie_diff_scanner/models/mec_empirical.py', ROOT/'reference/mec_empirical_reweight.cxx']
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in sources}
    identity_path = out/'source-identity.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == hashes, 'Preserve old profile after source changes'
    atomic_json(identity_path, hashes)
    profile=dict(sources=hashes,energy=args.energy,probe=args.probe,current=args.current,
                 q3max_override=args.q3max,orders=[8,12,16,24],adaptive_tolerances=[1e-6,1e-8],
                 adaptive_evaluation_cap=1000000,native_fd_steps=[2e-5,1e-5],native_fd_gate=3e-6)
    profile_path=out/'processing-identity.json'
    if profile_path.exists():
        assert json.loads(profile_path.read_text())==profile, 'Immutable numerical/profile mismatch'
    atomic_json(profile_path,profile)
    (out/'validator-source.py').write_bytes(Path(__file__).read_bytes())
    started=time.monotonic()
    with Slot():
        native=campaign(out)
        base=[1000180400, args.probe, args.current, 2000000201, args.energy, 2.15, .1, 0]
        meta=native_rows(native, [base], {} if args.q3max is None else {'NSV-Q3Max':args.q3max})
        parameters={k:jnp.asarray(meta[0]['integrator_registry' if k=='NSV-Q3Max' else 'registry'][k]['value'],dtype=jnp.float64)
                    for k in sorted(m.PARAMETER_KEYS)}
        fixture=meta[1]
        opts=dict(cluster_mass=fixture['cluster_mass'], recoil_mass=fixture['recoil_mass'],
                  final_mass=fixture['final_mass'], current=fixture['current'])
        assert fixture['hit_p4_mass'] == fixture['cluster_mass'] and fixture['incident_mass'] == 0.
        atomic_json(out/'fixture.json',dict(parameters={k:float(v) for k,v in parameters.items()},native=fixture,header=meta[0]))
        values=[]; gradients=[]
        for order in (8,12,16,24):
            print(f'Empirical reweight pure rule {order} value/AD',flush=True)
            rule=gauss_legendre(order)
            fn=jax.jit(lambda p:m.integral(p,base[4],rule,rule,**opts).value)
            val,grad=jax.jit(jax.value_and_grad(fn))(parameters)
            values.append(dict(order=order,value=float(val)))
            gradients.append({k:float(v) for k,v in grad.items()})
            atomic_json(out/'refinement-progress.json',dict(values=values,gradients=gradients))
            assert np.isfinite(val) and all(np.isfinite(v) for v in grad.values())
        relative=abs(values[-1]['value']-values[-2]['value'])/abs(values[-1]['value'])
        dg=max(abs(gradients[-1][k]-gradients[-2][k])*max(abs(float(parameters[k])),.001)/abs(values[-1]['value']) for k in parameters)
        assert relative<2e-8 and dg<2e-7, ('Quadrature refinement',relative,dg)
        # This is the untouched native dTl/dcos integrand, independently
        # integrated over the source rectangle, not the W/Q2 quadrature below.
        adaptive=[]
        for tolerance in (1e-6,1e-8):
            row=list(base);row[5:]=[tolerance,1000000,3]
            print(f'Empirical independent native adaptive domain check tol={tolerance}',flush=True)
            result=native_rows(native,[row],parameters)[1]
            adaptive.append(result)
            atomic_json(out/'native-adaptive-progress.json',adaptive)
            assert result['numerical_status']==0, ('Native adaptive failed',result)
            assert result['numerical_evaluations']<result['requested_evaluation_cap'], ('Native adaptive budget exhausted',result)
        for item in adaptive:
            assert abs(item['value']-values[-1]['value']) <= max(2e-7*abs(values[-1]['value']),5*item['numerical_error'])
        # Native Fast/MISER result is a separately labelled diagnostic only.
        row=list(base);row[5:]=[0.,0.,2]
        fast=native_rows(native,[row],parameters)[1]
        atomic_json(out/'native-fast-diagnostic.json',dict(result=fast,accepted_for_refinement=False,
            reason='Default stochastic Fast/MISER procedure supplies no estimated error in the native Integral return.'))
        atomic_json(out/'pilot.json',dict(passed=True,values=values,gradients=gradients,
            value_refinement=relative,gradient_refinement=dg,adaptive=adaptive,fast_diagnostic=fast,
            sources=hashes,scope='One explicit stationary weak native reweighting domain, all four live controls in AD; XML FD requires --xml.'))
    if args.xml:
        rule=gauss_legendre(24)
        node_fn=jax.jit(lambda p:m.quadrature_nodes(p,base[4],rule,rule,**opts))
        def reference(p):
            nodes=node_fn(p);active=np.asarray(nodes.weights)>0
            ws=np.asarray(nodes.w)[active];qs=np.asarray(nodes.q2)[active];weights=np.asarray(nodes.weights)[active]
            mass,ml=opts['cluster_mass'],opts['final_mass'];e=base[4]
            el=e-(ws*ws-mass*mass+qs)/(2*mass);pl=np.sqrt(el*el-ml*ml)
            cosine=(2*e*el-ml*ml-qs)/(2*e*pl);jac=2*mass*e*pl/ws
            low,hi,cmin,_=map(float,m.rectangle(e,ml,p['NSV-Q3Max']))
            assert np.all(el>=low-2e-13) and np.all(el<=hi+2e-13)
            assert np.all(cosine>=cmin-2e-13) and np.all(cosine<=1.+2e-13)
            rows=[[*base[:5],float(t),float(c),1] for t,c in zip(el-ml,cosine)]
            result=native_rows(native,rows,p)
            return math.fsum(r['value']*float(w/j) for r,w,j in zip(result[1:],weights,jac))
        checks=[]
        for key in parameters:
            with Slot():
                assert hashes=={str(p.relative_to(ROOT)):sha(p) for p in sources}
                columns=[];scale=max(abs(float(parameters[key])),.001)
                for fraction in (2e-5,1e-5):
                    h=scale*fraction
                    plus={**parameters,key:parameters[key]+h};minus={**parameters,key:parameters[key]-h}
                    fd=(reference(plus)-reference(minus))/(2*h)
                    error=abs(fd-gradients[-1][key])*scale/abs(values[-1]['value'])
                    columns.append(dict(step=h,fd=fd,ad=gradients[-1][key],scaled_error=error))
                    atomic_json(out/('fd-'+key+'.json'),columns)
                    assert error<3e-6,(key,error)
                checks.append(dict(parameter=key,checks=columns))
                print(f'Empirical reweight native XML {len(checks)}/4: {key}',flush=True)
                atomic_json(out/'xml-progress.json',checks)
        atomic_json(out/'qualification.json',dict(passed=True,pilot=sha(out/'pilot.json'),columns=checks,
            new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-started,sources=hashes,
            scope='Explicit stationary weak deterministic native reweighting-domain projection. Default MISER procedure separate; EM and normal selected-QE total excluded.'))
    print('Empirical reweight bounded validation complete',flush=True)


if __name__=='__main__':
    main()
