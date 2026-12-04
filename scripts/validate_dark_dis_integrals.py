#!/usr/bin/env python3
"""Checkpointed finite dark-DIS native-density projection and full XML checks.

Uses the unchanged checked native density observer, not its owning stochastic
Integral. Both live numerical nodes and their weights are recomputed for every
native XML stencil; native densities never enter standalone execution.
"""
import argparse,contextlib,fcntl,json,os,sys,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Target
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import dark_dis_integrals as model,dis_structure as sf
from direct_native_campaign import DirectCampaign,sha,digest,configuration_snapshot
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/dark-dis'

@contextlib.contextmanager
def slot(label):
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print(label+'; waiting/active, completed units checkpointed',flush=True)
    t=threading.Thread(target=pulse,daemon=True);t.start();print(label,flush=True)
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:fcntl.flock(lock,fcntl.LOCK_EX);yield
    finally:stop.set();t.join()


def profile(mode):
    path=BASE/f'pilot-v2/Velocity{mode}-chiral-inputs.json';saved=json.loads(path.read_text());meta=saved['native'][0]
    hit=2212 if mode==0 else 2112
    options=dict(target=Target(1000060120,12,6),hit_pdg=hit,probe_pdg=2000010000,dark_mass=meta['dark_mass'],mediator_mass=meta['mediator_mass'],hit_mass=meta['proton_mass'] if hit==2212 else meta['neutron_mass'],neutron_mass=meta['neutron_mass'],photon_test_mass=meta['photon_test_mass'],epsilon=meta['epsilon'],velocity_mode=mode,constants=sf.Constants(meta['proton_mass'],meta['neutron_mass'],meta['lightest_charm_hadron_mass']),**saved['flags'])
    return saved,options


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--pilot',action='store_true');ap.add_argument('--orders',nargs=2,type=int,help='Explicit coarse/fine q-and-x orders; scientific identity records both');args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    seal=json.loads((BASE/'density-seal-v1/seal.json').read_text());assert seal['passed']
    assert all(Path(p).is_file() and sha(p)==h for p,h in seal['hashes'].items()),'Accepted density identity drift'
    paths=[Path(p) for p in seal['hashes']]+[ROOT/'src/genie_diff_scanner/models/dark_dis_integrals.py',ROOT/'src/genie_diff_scanner/models/dis_integrals.py',Path(__file__),ROOT/'tests/test_dark_dis_integrals.py',ROOT/'scripts/check_dark_dis_integrals_isolated.py',BASE/'density-seal-v1/seal.json']
    config=dict(pilot=args.pilot,orders=args.orders or ([4,8] if args.pilot else [12,20]),profiles=[0,2],energy=20.,w_bounds=[1.4,1.8],q2_bounds=[.5,1.2],gates=dict(native_value=3e-10,native_fd=3e-5,value_refinement=2e-7,full_jacobian_refinement=3e-6))
    cp=out/'processing-config.json'
    if cp.exists():assert json.loads(cp.read_text())==config
    else:atomic_json(cp,config)
    paths.append(cp)
    paths += [Path(m.__file__).resolve() for n,m in tuple(sys.modules.items()) if n.startswith('genie_diff_scanner') and getattr(m,'__file__','').endswith('.py')]
    identity={str(p):sha(p) for p in paths};ip=out/'identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity,'Preserve mismatching evidence; new output required'
    else:atomic_json(ip,identity)
    native=DirectCampaign(out/'native',ROOT/'out/reference/dark_dis_checked',paths,genie=Path(os.environ['GENIE']),tune='GDM18_00a_00_000',native_profile='ordinary_dark_BY_BYPDF_finite_W_Q2_density_projection_no_owning_Integral_no_skip_bits',timeout=300)
    grid=prepare(load(ROOT/'out/runtime-assets/GRV98lo_patched.LHgrid'));reports=[]
    bounds=dict(w_bounds=(1.4,1.8),q2_bounds=(.5,1.2));energy=20.
    for mode in (0,2):
        saved,options=profile(mode);p=saved['parameters'];names=tuple((g,k) for g in p for k in p[g]);vector=jnp.asarray([p[g][k] for g,k in names]);scales=np.maximum(abs(np.asarray(vector)),.1)
        unpack=lambda v:{g:{k:v[j] for j,(gg,k) in enumerate(names) if gg==g} for g in p}
        def fun(v,order):return model.integral(grid,unpack(v),energy,**bounds,q_order=order,x_order=order,**options).values[0]
        coarse,fine=tuple(args.orders) if args.orders else ((4,8) if args.pilot else (12,20))
        if coarse<2 or fine<=coarse:raise ValueError('Require 2 <= coarse < fine')
        label=f'Velocity{mode}'
        for order in (coarse,fine):
            result=out/f'{label}-order{order}.npz';receipt=result.with_suffix('.json')
            if receipt.exists():assert sha(result)==json.loads(receipt.read_text())['sha256'];continue
            with slot(f'Dark DIS finite {label} order{order} value/full XML Jacobian'):
                start=time.monotonic();fn=jax.jit(lambda v:fun(v,order));value=np.asarray(fn(vector));jac=np.asarray(jax.jit(jax.jacfwd(lambda v:fun(v,order)))(vector));assert np.isfinite(value) and np.isfinite(jac).all()
                np.savez_compressed(result,value=value,jacobian=jac,vector=np.asarray(vector));atomic_json(receipt,dict(sha256=sha(result),seconds=time.monotonic()-start,names=names,order=order,bounds=bounds));jax.clear_caches()
            time.sleep(2)
        a=np.load(out/f'{label}-order{coarse}.npz');b=np.load(out/f'{label}-order{fine}.npz');den=max(abs(float(b['value'])),1e-25)
        value_ref=float(abs(a['value']-b['value'])/den);jac_ref=float(np.max(abs(a['jacobian']-b['jacobian'])*scales/den))
        atomic_json(out/f'{label}-refinement.json',dict(value=value_ref,full_jacobian=jac_ref,orders=[coarse,fine]))
        if not args.pilot:assert value_ref<2e-7 and jac_ref<3e-6,(label,value_ref,jac_ref)
        geometry={k:options[k] for k in ('hit_mass','dark_mass','neutron_mass','photon_test_mass','epsilon')}
        native_nodes=jax.jit(lambda vv:model.nodes(grid,unpack(vv),energy,**bounds,q_order=fine,x_order=fine,**geometry))
        def native_integral(v,tag):
            pp=unpack(v);xp=out/f'{label}-{tag}.json'
            processing=dict(parameters={g:{k:float(z) for k,z in pp[g].items()} for g in pp},bounds=bounds,energy=energy,q_order=fine,x_order=fine,processing_identity=digest(identity),native_identity=native.identity_hash,options={k:str(z) for k,z in options.items()})
            if xp.exists():assert digest(json.loads(xp.read_text())['processing'])==digest(processing),'Native integral checkpoint mismatch'
            with slot(f'Dark DIS finite {label} native {tag}'):
                start=time.monotonic();x,y,weight,valid=native_nodes(v)
                x,y,weight=map(np.asarray,(x,y,weight));keep=weight!=0;assert valid
                nodes_file=out/f'{label}-{tag}-nodes.npz'
                if nodes_file.exists():
                    old=np.load(nodes_file);assert np.array_equal(old['x'],x[keep]) and np.array_equal(old['y'],y[keep]) and np.array_equal(old['weight'],weight[keep]);assert sha(nodes_file)==json.loads(xp.read_text())['nodes_sha256']
                else:np.savez_compressed(nodes_file,x=x[keep],y=y[keep],weight=weight[keep],vector=np.asarray(v),total_node_count=len(weight))
                rows=[[1000060120,options['hit_pdg'],2000010000,energy,float(xx),float(yy),0,0,0,0] for xx,yy in zip(x[keep],y[keep])]
                overrides=dict(saved['overrides']);prefix={'cross_section':'own','structure':'sf','pdf':'pdf'}
                for g in pp:
                    for k,z in pp[g].items():overrides[prefix[g]+':'+k]=float(z)
                data=native(label,rows,overrides);h=data[0]
                for g,key in [('cross_section','registry'),('structure','sf_registry'),('pdf','pdf_registry')]:
                    for k,z in pp[g].items():assert float(h[key][k]['value'])==float(z),(g,k,'readback')
                assert h['dark_mass']==.1 and h['mediator_mass']==.3
                assert all(r['valid_process'] and r['valid_kinematics'] and r['charm_value']==0 for r in data[1:])
                values=np.asarray([r['value'] for r in data[1:]]);value=float(np.dot(values,weight[keep]));atomic_json(xp,dict(value=value,tag=tag,rows=len(rows),total_node_count=len(weight),seconds=time.monotonic()-start,processing=processing,nodes_path=str(nodes_file),nodes_sha256=sha(nodes_file),native_cache_key=digest(dict(identity=native.identity_hash,model=label,rows=rows,overrides=overrides)),weight_sha256=digest(weight[keep].tolist()),native_identity_hash=native.identity_hash,request_digest=digest(dict(model=label,rows=rows,overrides=overrides))))
            time.sleep(2);return value
        actual=native_integral(vector,'baseline');error=abs(actual-float(b['value']))/den;assert error<3e-10,(label,error)
        checks=[]
        if not args.pilot:
            for j,(g,k) in enumerate(names):
                for fraction in (5e-5,1.25e-5):
                    step=fraction*scales[j];vals=[native_integral(vector.at[j].add(sign*step),f'xml{j}-step{fraction}-sign{sign}') for sign in (-1,1)];fd=(vals[1]-vals[0])/(2*step);err=abs(fd-b['jacobian'][j])*scales[j]/den
                    assert err<3e-5,(label,g,k,fraction,err);checks.append(dict(group=g,key=k,step=step,native_fd=fd,jax=float(b['jacobian'][j]),scaled_error=float(err)));atomic_json(out/f'{label}-xml-progress.json',checks)
                print(f'Dark DIS finite {label} XML {j+1}/28 {g}:{k} passed',flush=True)
        report=dict(profile=label,hit_pdg=options['hit_pdg'],energy=energy,bounds=bounds,parameters=p,nominal_value=float(b['value']),native_value=actual,relative_error=error,refinement=dict(value=value_ref,full_jacobian=jac_ref),xml_checks=checks);reports.append(report);atomic_json(out/'progress.json',reports)
    assert all(sha(p)==h for p,h in identity.items()),'Production/source identity drift at completion'
    assert configuration_snapshot(native.genie,native.tune)==native.identity['configuration_namespace'],'Native XML namespace drift at completion'
    assert all(sha(p)==h for p,h in native.identity['files'].items()),'Native source/library/PDG drift at completion'
    loaded={}
    for rp in native.cache.glob('*.json'):
        rr=json.loads(rp.read_text());assert sha(native.cache/(rp.stem+'.json.gz'))==rr['output_sha256'];loaded.update(rr['loaded_image_hashes'])
    assert all(sha(p)==h for p,h in loaded.items()),'Loaded native image drift at completion'
    atomic_json(out/'summary.json',dict(state='pilot' if args.pilot else 'native_XML_passed',profiles=reports,identity_sha256=sha(ip),native_identity_hash=native.identity_hash,fresh_native_calls=native.calls,reused_native_calls=native.cached,units='GeV^-2 per stationary C12 nucleus',scope='finite W1.4–1.8/Q².5–1.2 at E20;fixed dark/mediator .1/.3;BY/BYPDF floors .8/.91;no owning total,nuclear motion or mass derivatives',isolated_execution_qualified=False))

if __name__=='__main__':main()
