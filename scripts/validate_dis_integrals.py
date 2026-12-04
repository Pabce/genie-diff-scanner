#!/usr/bin/env python3
"""Bounded native quadrature and moving-XML checks for DIS/charm projections."""
import argparse,fcntl,json,time,threading,contextlib
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import dis_integrals as di
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.core import Target,Current
from validate_dis_general import ROOT,GENIE,source_files,parameters,options
from direct_native_campaign import DirectCampaign,sha


@contextlib.contextmanager
def progress(label):
    stop=threading.Event();start=time.monotonic()
    def heartbeat():
        while not stop.wait(15):print(f'{label}: active {time.monotonic()-start:.0f}s; previous completed units remain checkpointed',flush=True)
    worker=threading.Thread(target=heartbeat,daemon=True);worker.start()
    print(label,flush=True)
    try:yield
    finally:stop.set();worker.join()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    native=DirectCampaign(out,ROOT/'out/reference/dis_general',source_files(),genie=GENIE,timeout=120)
    paths=[Path(__file__),ROOT/'scripts/validate_dis_general.py',*[ROOT/'src/genie_diff_scanner/models'/n for n in ('dis_integrals.py','dis_general.py','charm_dis.py','inelastic_phase_space.py','dis_structure.py')]]
    identity={str(p.relative_to(ROOT)):sha(p) for p in paths}
    grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'));results=[]
    for model in ('CHARM','QPM'):
        label=model+'-CC-C12-bin';e=20.;m=.938272081;probe=14;target=1000060120
        overrides={} if model=='CHARM' else {'sf:PDF-Q2min':.91,'pdf:PDF-Q2min':.86}
        raw=native(model,[[target,2212,probe,1,e,.1,.4,0,0,0,0,m]],overrides);p=parameters(raw[0],model)
        opts=dict(target=Target(target,12,6),hit_pdg=2212,probe_pdg=probe,current=Current.CC,mass=m,lepton_mass=raw[1]['lepton_mass'],**options(raw[0],model))
        geometry={k:v for k,v in opts.items() if k in ('mass','lepton_mass','current','phase_space','model','pdf_model','charm_pdf_model','charm_off')}
        bounds=dict(q2_bounds=(.85,1.15),x_bounds=(.03,.2),log_panels=3)
        def native_integral(parameters_,order,changes):
            x,y,w,valid=di.nodes(grid,parameters_,e,family=model,q_order=order,x_order=order,**bounds,**geometry)
            assert valid;xx,yy,ww=map(np.asarray,(x,y,w));active=ww!=0;xx,yy,ww=xx[active],yy[active],ww[active]
            rows=[[target,2212,probe,1,e,float(a),float(b),0,0,0,0,m] for a,b in zip(xx,yy)]
            values=native(model,rows,changes);resolved=parameters(values[0],model)
            if resolved!=parameters_:raise AssertionError('Native parameter vector differs from moving-node parameters')
            return float(np.dot(ww,np.array([v['value'] for v in values[1:]]))),len(rows)
        rules=[];grads=[]
        for order in (2,4,6):
            fn=lambda par:di.integral(grid,par,e,family=model,q_order=order,x_order=order,**bounds,**opts)
            with progress(label+f' compile/value/gradient order{order}'):
                value,gradient=jax.jit(jax.value_and_grad(fn))(p);value=float(value);gradient=jax.tree_util.tree_map(lambda v:float(v),gradient)
            expected,count=native_integral(p,order,overrides)
            np.testing.assert_allclose(value,expected,rtol=5e-10,atol=1e-28)
            rules.append(dict(order=order,value=value,native=expected,native_rows=count,gradient=gradient));grads.append(gradient)
            atomic_json(out/(label+'-rules.json'),dict(rules=rules,source_identity=identity))
            print(label+f' order{order}: {count} nonzero native nodes passed',flush=True)
        fine=rules[-1];coarse=rules[-2]
        value_change=abs(fine['value']-coarse['value'])/max(abs(fine['value']),1e-22)
        grad_changes=[]
        for consumer in p:
            for key,value in p[consumer].items():
                error=abs(grads[-1][consumer][key]-grads[-2][consumer][key])*max(abs(value),.1)/max(abs(fine['value']),1e-22)
                grad_changes.append(error)
        atomic_json(out/(label+'-refinement.json'),dict(value_relative_change=value_change,max_scaled_gradient_change=max(grad_changes),value_gate=3e-7,gradient_gate=5e-5))
        if value_change>3e-7 or max(grad_changes)>5e-5:raise AssertionError('DIS integral refinement failed; retain native checkpoint and refine panels')
        selected=[('charm',k) for k in ('Charm-Mass','CKM-Vcd','CKM-Vcs')]
        if model=='QPM':selected += [('structure',k) for k in ('BY-A','BY-B','PDF-Q2min','Charm-Mass')]
        checks=[]
        for consumer,key in selected:
            origin=p[consumer][key];prefix={'charm':'charm','structure':'sf'}[consumer]
            for fraction in (5e-5,1.25e-5):
                h=fraction*max(abs(origin),.1);pair=[]
                for sign in (-1,1):
                    pp={c:dict(v) for c,v in p.items()};pp[consumer][key]=origin+sign*h;change={**overrides,prefix+':'+key:origin+sign*h}
                    expected,count=native_integral(pp,6,change);pair.append(expected)
                fd=(pair[1]-pair[0])/(2*h);ad=fine['gradient'][consumer][key]
                error=abs(fd-ad)*max(abs(origin),.1)/max(abs(fine['value']),1e-22)
                record=dict(consumer=consumer,key=key,step=h,AD=ad,native_FD=fd,max_scaled_error=error)
                checks.append(record);atomic_json(out/(label+'-derivatives.json'),checks)
                if error>5e-5:raise AssertionError(('Moving-boundary native FD failed',record))
            print(label+' moving-integral XML '+consumer+':'+key+' passed both steps',flush=True)
        results.append(dict(profile=label,rules=rules,checks=checks,scope='Bounded finite x/Q² projection with explicit moving PDF/charm boundaries; only listed integral coordinates checked'))
    if identity!={str(p.relative_to(ROOT)):sha(p) for p in paths}:raise RuntimeError('Processing source changed during campaign')
    atomic_json(out/'summary.json',dict(passed=True,profiles=results,sources=identity,native_identity=native.identity_hash,native_configs=native.calls,scope='Finite-bin pilot, not full native total or general integral qualification'))

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('DIS integral pilot waiting for shared slot',flush=True);time.sleep(15)
        main()
