"""Bounded, checkpointed pure reaction full-support refinement diagnostics.

No native runtime is needed. Each rule is a separate bounded heavy unit with
blocking flock, 20-second stdout heartbeat, atomic arrays/receipt, and a two
second released-lock handoff. Resume verifies source and array identities and
recomputes quadrature nodes/weights and scalar contractions.
"""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import threading
import time
import os

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'audit/full-port-execution-2026-10-31/strange-kaon-reaction-integrals'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(path, data):
    tmp = Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def worker(directory, order):
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    import numpy as np
    from genie_diff_scanner.models import strange_kaon as density, strange_kaon_reaction_integrals as model
    from genie_diff_scanner.core import Target
    fixture = json.loads((directory/'inputs.json').read_text())
    constants = density.Constants(*fixture['constants'])
    opts = dict(reaction=fixture['reaction'], target=Target(1000060120,12,6), probe_pdg=14,
                hit_mass=fixture['hit_mass'], lepton_mass=fixture['lepton_mass'],
                constants=constants, momentum_order=order[0], angular_order=order[1], kaon_order=order[2])
    vector = jnp.asarray([fixture['parameters'][k] for k in density.KEYS])
    scales = np.maximum(abs(np.asarray(vector)),.1)
    p = dict(zip(density.KEYS, vector))
    fn = lambda v: model.prediction(dict(zip(density.KEYS, v)), 2., **opts).values[0]
    name = 'rule-'+'-'.join(map(str,order))
    dest = directory/(name+'.npz')
    meta = directory/(name+'.json')
    points, weights, bounds = model.rule(2., **{k:v for k,v in opts.items() if k not in ('target','probe_pdg')})
    if meta.exists():
        receipt = json.loads(meta.read_text())
        assert receipt['sha256']==sha(dest)
        data = np.load(dest)
        np.testing.assert_array_equal(points, data['points'])
        np.testing.assert_array_equal(weights, data['weights'])
        np.testing.assert_array_equal(vector, data['vector'])
        # Independent saved-density contraction; no summary-only cache trust.
        np.testing.assert_allclose(np.dot(data['weights'],data['azimuth_values']), data['value'],rtol=3e-15)
        np.testing.assert_allclose(data['weights']@data['azimuth_jacobian'], data['jacobian'],rtol=3e-14,atol=1e-28)
        print('Verified pure checkpoint',name,flush=True)
        return
    started = time.monotonic()
    value_cache=directory/(name+'-values.npz')
    value_meta=value_cache.with_suffix('.json')
    jac_cache=directory/(name+'-jacobian.npz')
    jac_meta=jac_cache.with_suffix('.json')
    def node(v, x):
        r = model.azimuth.azimuth(dict(zip(density.KEYS, v)), 2., *x,
            **{k:val for k,val in opts.items() if not k.endswith('_order')})
        return r.values[0], r.value_status[0]
    value_node = lambda v,x: node(v,x)[0]
    active = np.asarray(weights)!=0
    stage_identity=dict(sources=json.loads((directory/'identity.json').read_text())['sources'],input_sha256=sha(directory/'inputs.json'),order=list(order))
    if value_meta.exists():
        r=json.loads(value_meta.read_text());assert r['identity']==stage_identity and sha(value_cache)==r['sha256']
        d=np.load(value_cache);np.testing.assert_array_equal(d['points'],points);np.testing.assert_array_equal(d['weights'],weights)
        values,statuses=d['values'],d['statuses'];print('Verified source-bound node-value stage',name,flush=True)
    else:
        print('Pure reaction full-support values/status',order,len(points),'Tk nodes',flush=True)
        values,statuses=jax.jit(lambda v:jax.lax.map(lambda x:node(v,x),points,batch_size=8))(vector)
        values,statuses=np.asarray(values),np.asarray(statuses)
        tmp=directory/(name+'-values.tmp.npz');np.savez_compressed(tmp,values=values,statuses=statuses,points=np.asarray(points),weights=np.asarray(weights));tmp.replace(value_cache)
        save(value_meta,dict(identity=stage_identity,sha256=sha(value_cache)))
    assert np.all(statuses[active]<=1),dict(statuses=np.unique(statuses[active],return_counts=True))
    if jac_meta.exists():
        r=json.loads(jac_meta.read_text());assert r['identity']==stage_identity and sha(jac_cache)==r['sha256']
        jacobian_nodes=np.load(jac_cache)['jacobian'];print('Verified source-bound full-Jacobian node stage',name,flush=True)
    else:
        print('Pure reaction full-support all-six node Jacobian',order,flush=True)
        jacobian_nodes=np.asarray(jax.jit(lambda v:jax.lax.map(lambda x:jax.jacfwd(value_node)(v,x),points,batch_size=8))(vector))
        tmp=directory/(name+'-jacobian.tmp.npz');np.savez_compressed(tmp,jacobian=jacobian_nodes);tmp.replace(jac_cache)
        save(jac_meta,dict(identity=stage_identity,sha256=sha(jac_cache)))
    value = np.dot(np.asarray(weights)[active],values[active])
    jac = np.asarray(weights)[active]@jacobian_nodes[active]
    assert np.isfinite(value) and np.isfinite(jac).all()
    tmp = directory/(name+'.tmp.npz')
    np.savez_compressed(tmp, value=value,jacobian=jac,vector=np.asarray(vector),scales=scales,
        points=np.asarray(points),weights=np.asarray(weights),azimuth_values=values,
        azimuth_jacobian=jacobian_nodes,statuses=statuses,bounds=np.asarray(bounds))
    tmp.replace(dest)
    save(meta,dict(order=order,sha256=sha(dest),seconds=time.monotonic()-started,
        value=float(value),scaled_jacobian=(jac*scales/value).tolist(),nodes=len(points)))
    print('Checkpointed pure reaction',name,float(value),'seconds',time.monotonic()-started,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reaction',choices=['NP','PP'],required=True)
    parser.add_argument('--directory',default=str(BASE/'pure-v2'))
    parser.add_argument('--orders',default='16,16,32;32,32,64')
    parser.add_argument('--worker',action='store_true')
    args=parser.parse_args()
    directory=Path(args.directory).resolve()
    orders=[tuple(map(int,x.split(','))) for x in args.orders.split(';')]
    if args.worker:
        assert len(orders)==1
        worker(directory,orders[0]);return
    directory.mkdir(parents=True,exist_ok=True)
    state={'unit':'preflight'};stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('Reaction full-support pure:',state['unit'],';completed rules atomically checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        fixture_source=ROOT/f'audit/full-port-execution-2026-10-31/strange-kaon/projection-pilot-v2/{args.reaction}-derivative-inputs.json'
        f=json.loads(fixture_source.read_text())
        fixture=dict(reaction=args.reaction,parameters=f['parameters'],constants=f['native'][0]['constants'],
            hit_mass=f['native'][1]['hit_mass'],lepton_mass=f['native'][1]['lepton_mass'],
            profile=f'{args.reaction} C12 +14 E2 GeV FULL outgoing support',source=str(fixture_source),source_sha256=sha(fixture_source))
        sources=[Path(__file__),ROOT/'tests/test_strange_kaon_reaction_integrals.py',*[ROOT/'src/genie_diff_scanner/models'/f'{x}.py' for x in ('strange_kaon_reaction_integrals','strange_kaon_azimuth','strange_kaon_projection','strange_kaon','strange_kaon_matrix')]]
        identity=dict(sources={str(p):sha(p) for p in sources},inputs=fixture,
            gates=dict(value_refinement=2e-7,scaled_six_jacobian_refinement=3e-6,
                       native_value=2e-7,native_two_step_five_point_FD=3e-6),
            per_rule_timeout_seconds=360,initial_rules=[[16,16,32],[32,32,64]],
            scope='One bounded selected reaction contribution; native checks follow pure refinement; no tune/p+n total qualification')
        ip=directory/'identity.json'
        if ip.exists():assert json.loads(ip.read_text())==identity,'Use a fresh directory after source/input/gate change'
        else:save(ip,identity)
        save(directory/'inputs.json',fixture)
        for order in orders:
            state['unit']='waiting/running rule '+str(order)
            with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                command=[sys.executable,str(Path(__file__).resolve()),'--worker','--reaction',args.reaction,'--directory',str(directory),'--orders',','.join(map(str,order))]
                with (directory/('rule-'+'-'.join(map(str,order))+'.log')).open('a') as stream:
                    r=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=360)
                r.check_returncode()
            time.sleep(2)
            print('Pure rule unit complete',order,flush=True)
        import numpy as np
        if len(orders)>1:
            arrays=[np.load(directory/('rule-'+'-'.join(map(str,o))+'.npz')) for o in orders]
            low,high=arrays[-2:]
            ve=float(abs(high['value']-low['value'])/abs(high['value']))
            ge=float(np.max(abs(high['jacobian']-low['jacobian'])*high['scales']/abs(high['value'])))
            comparable = all(a<=b for a,b in zip(orders[-2],orders[-1])) and orders[-2]!=orders[-1]
            report=dict(orders=orders,value_refinement=ve,scaled_six_jacobian_refinement=ge,
                componentwise_refinement_pair=comparable,
                passed=comparable and ve<2e-7 and ge<3e-6,stage='pure diagnostic; native not run')
            save(directory/'comparison.json',report)
            print(json.dumps(report),flush=True)
        assert all(sha(p)==h for p,h in identity['sources'].items())
    except Exception:
        import traceback
        save(directory/'failure.json',dict(traceback=traceback.format_exc(),state=state));raise
    finally:stop.set()


if __name__=='__main__':main()
