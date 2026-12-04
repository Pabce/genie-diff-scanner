#!/usr/bin/env python3
"""Cached KNO finite-W panel integrals with live PDF/W crossings and native checkpoints."""
import argparse,fcntl,json,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from direct_native_campaign import DirectCampaign,sha,digest
from validate_kno_dis import ROOT,GENIE,sources as direct_sources,parameters
from validate_kno_cached import source_files as cached_sources
from validate_dis_general import options
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Current,Target
from genie_diff_scanner.models import kno_cached_integrals as kno_integrals
from genie_diff_scanner.inventory.native import atomic_json
from archive_direct_raw import archive_completed


def main(lock):
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--current',choices=('EM','CC','NC'),default='EM')
    ap.add_argument('--probe',type=int);ap.add_argument('--hit',type=int,choices=(2212,2112),default=2212)
    ap.add_argument('--join-mode',choices=('cached',),default='cached');ap.add_argument('--columns',nargs='*',default=[])
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    bridge=ROOT/'audit/full-port-execution-2026-10-31/dis-general/kno-density-batch-bridge-v1/summary.json'
    b=json.loads(bridge.read_text());assert b['passed'] and b['new_binary_sha256']==sha(ROOT/'out/reference/kno_density_batch')
    paths=[p for p in cached_sources() if p.name not in ('kno_cached.cxx','kno_cached-build-command.json')]
    paths += [ROOT/'reference/kno_density_batch.cxx',ROOT/'out/reference/kno_density_batch-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/kno_density_batch',paths,genie=GENIE,
        native_profile='compact_cached_or_uncached_KNO; explicit_model_selector_and_input_flags; no_total')
    meta_binary='kno_dis' if args.join_mode=='uncached' else 'kno_cached'
    metadata=DirectCampaign(out/'metadata',ROOT/'out/reference'/meta_binary,direct_sources() if args.join_mode=='uncached' else cached_sources(),genie=GENIE,
        native_profile='single_row_KNO_metadata; explicit_'+args.join_mode+'_join; direct_flags')
    current=getattr(Current,args.current);ci={'EM':0,'CC':1,'NC':2}[args.current];probe=args.probe or (11 if ci==0 else 14)
    mass=.938272081 if args.hit==2212 else .939565413;e=10.
    base=[1000060120,args.hit,probe,ci,e,.2,.1,0,0,0,0,mass,0,0]
    overrides={'join:Wcut':1.75,'had:Wcut':1.65,'join:NRB-EM-XSecScale':.8,'sf:PDF-Q2min':.91,'pdf:PDF-Q2min':.86}
    meta=metadata('KNO',[base],overrides);p=parameters(meta[0]);opts=dict(target=Target(1000060120,12,6),hit_pdg=args.hit,probe_pdg=probe,current=current,
        mass=mass,nucleon_mass=mass,lepton_mass=meta[1]['lepton_mass'],**options(meta[0],'QPM'))
    opts['phase_space']=opts['phase_space']._replace(em_q2_min=meta[1]['em_q2_min'])
    grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'));bounds=dict(q2_bounds=(.15,.75),w_bounds=(1.4,1.405))
    files=[Path(__file__),ROOT/'scripts/validate_kno_dis.py',ROOT/'scripts/archive_direct_raw.py']+[ROOT/'src/genie_diff_scanner/models'/n for n in (
        'kno_cached_integrals.py','kno_pdf_crossings.py','kno_integrals.py','kno_dis.py','kno_cached.py','agky_kno.py','dis_integrals.py','dis_native_total_integrals.py','dis_general.py','dis_native_total.py','dis_structure.py','charm_dis.py','inelastic_phase_space.py','dis_em.py','inelastic_common.py')]
    files += [ROOT/'src/genie_diff_scanner/assets/grv98.py']
    processing={str(f.relative_to(ROOT)):sha(f) for f in files}
    identity=dict(sources=processing,parameters=p,bounds=bounds,options=repr(opts),join_mode=args.join_mode,native_identity=native.identity_hash,
        metadata_identity=metadata.identity_hash,bridge_sha256=sha(bridge),rules=[4,8],value_gate=3e-7,gradient_gate=5e-5)
    ip=out/'processing-identity.json'
    if ip.exists():assert digest(json.loads(ip.read_text()))==digest(identity)
    atomic_json(ip,identity);ih=digest(identity);functions={}
    for order in identity['rules']:
        def make(order):
            fn=lambda par:kno_integrals.integral(grid,par,e,q_order=order,x_order=order,log_panels=2,**bounds,**opts)
            panel=jax.jit(lambda par,wb:kno_integrals.panel_nodes(grid,par,e,wb,q_order=order,x_order=order,log_panels=2,q2_bounds=bounds['q2_bounds'],**opts))
            def nf(par):
                edges,valid,opened=kno_integrals.panel_edges(par,e,w_bounds=bounds['w_bounds'],**opts);assert valid and opened
                edges=np.asarray(edges);xs=[];ys=[];ws=[]
                for lo,hi in zip(edges[:-1],edges[1:]):
                    if hi<=lo:continue
                    x,y,w,good=panel(par,np.asarray([lo,hi]));assert good
                    x,y,w=map(np.asarray,(x,y,w));mask=w!=0
                    xs.append(x[mask]);ys.append(y[mask]);ws.append(w[mask])
                return np.concatenate(xs),np.concatenate(ys),np.concatenate(ws),True
            return jax.jit(fn),jax.jit(jax.value_and_grad(fn)),nf
        functions[order]=make(order)
    def compute(order,par,changes,tag,gradient):
        checkpoint=out/(tag+'.json');request=dict(identity=ih,parameters=par,overrides=changes,order=order,gradient=gradient)
        if checkpoint.exists():
            record=json.loads(checkpoint.read_text());assert record['request']==request;return record
        print('Compute KNO integral vector '+tag,flush=True);started=time.monotonic();fn,vg,nf=functions[order]
        if gradient:value,g=vg(par);g=jax.tree_util.tree_map(float,g)
        else:value=fn(par);g=None
        value=float(value);assert np.isfinite(value)
        if g is not None:assert all(np.isfinite(x) for x in jax.tree_util.tree_leaves(g))
        x,y,w,valid=nf(par);assert valid;x,y,w=map(np.asarray,(x,y,w));mask=w!=0;x,y,w=x[mask],y[mask],w[mask]
        rows=[]
        for xx,yy in zip(x,y):r=list(base);r[5:7]=[float(xx),float(yy)];rows.append(r)
        raw=native('KNO' if args.join_mode=='uncached' else 'KNO-CACHED',rows,changes);assert parameters(raw[0])==par
        expected=float(np.dot(w,[r['value'] for r in raw[1:]]));np.testing.assert_allclose(value,expected,rtol=5e-10,atol=1e-28)
        record=dict(request=request,value=value,native=expected,gradient=g,native_nodes=len(w),seconds=time.monotonic()-started)
        atomic_json(checkpoint,record);archive_completed(out);print(f'KNO integral {tag}: {value:.14g}, {len(w)} native nodes, {record["seconds"]:.1f}s',flush=True);return record
    records=[]
    for order in identity['rules']:
        records.append(compute(order,p,overrides,'nominal-'+str(order),True))
        fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2.);fcntl.flock(lock,fcntl.LOCK_EX)
        assert processing=={str(f.relative_to(ROOT)):sha(f) for f in files}
    a,z=records[-2:];dv=abs(a['value']-z['value'])/abs(z['value'])
    def columns(tree):
        for consumer in sorted(tree):
            if consumer=='dis':
                for child in sorted(tree[consumer]):
                    for key in sorted(tree[consumer][child]):yield (consumer,child,key)
            else:
                for key in sorted(tree[consumer]):yield (consumer,key)
    def get(tree,path):
        for key in path:tree=tree[key]
        return tree
    keys=list(columns(p));dg=max(abs(get(a['gradient'],path)-get(z['gradient'],path))*max(abs(get(p,path)),.1)/abs(z['value']) for path in keys)
    refinement=dict(value=dv,gradient=dg,value_gate=identity['value_gate'],gradient_gate=identity['gradient_gate'])
    atomic_json(out/'refinement.json',refinement);assert dv<identity['value_gate'] and dg<identity['gradient_gate'],refinement
    checks=[];selected=set(args.columns);assert selected<=set(':'.join(path) for path in keys)
    for path in keys:
        if selected and ':'.join(path) not in selected:continue
        origin=get(p,path);prefix={'join':'join','hadronizer':'had'}[path[0]] if path[0]!='dis' else {'xsec':'top','structure':'sf','pdf':'pdf','charm':'charm'}[path[1]]
        for fraction in ((2.5e-6,6.25e-7) if path==('join','Wcut') else (5e-5,1.25e-5)):
            step=fraction*max(abs(origin),.1);pair=[]
            for sign in (-1,1):
                par=json.loads(json.dumps(p));node=par
                for key in path[:-1]:node=node[key]
                node[path[-1]]=origin+sign*step;changes={**overrides,prefix+':'+path[-1]:origin+sign*step}
                pair.append(compute(8,par,changes,'fd-'+'-'.join(path)+f'-{fraction}-{sign}',False))
            fd=(pair[1]['native']-pair[0]['native'])/(2*step);error=abs(fd-get(z['gradient'],path))*max(abs(origin),.1)/abs(z['value'])
            record=dict(path=path,step=step,scaled_error=error);checks.append(record);atomic_json(out/'progress.json',checks);assert error<3e-5,record
        print('KNO integral XML passed '+':'.join(path),flush=True)
        fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2.);fcntl.flock(lock,fcntl.LOCK_EX)
    assert processing=={str(f.relative_to(ROOT)):sha(f) for f in files}
    atomic_json(out/'summary.json',dict(passed=True,identity=ih,value=z['value'],refinement=refinement,checks=checks,
        current=args.current,probe=probe,hit=args.hit,join_mode=args.join_mode,sources=processing,
        full_represented_xml=not selected,scope='One narrow frozen-PDF-Q finite Q2/W bin with explicit W/PDF crossings; independent top/hadronizer cuts; no full total/tune or coincident-cut derivative qualification'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('KNO integral campaign waiting/running; completed rules/native vectors checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('KNO integral pilot waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main(lock)
    finally:stop.set()
