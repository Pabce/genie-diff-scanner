#!/usr/bin/env python3
"""Bounded native LHAPDF6 reader comparison; source/asset-locked resumable oracle."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import threading
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets import lhagrid as lh

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'audit/full-port-execution-2026-10-31/hedis/source-plan-v1/cteq6-acquisition.json'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, data):
    tmp = p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(data, indent=2)+'\n'); tmp.replace(p)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--reuse-native',type=Path)
    args=ap.parse_args(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    acquired=json.loads(ASSET.read_text()); files={Path(r['path']).name:r for r in acquired['files']}
    for record in files.values(): assert sha(record['path']) == record['sha256']
    member=files['cteq6_0000.dat']; grid=lh.load(member['path'],expected_sha256=member['sha256'],force_positive=1,interpolator='logcubic')
    source=[Path(__file__),ROOT/'src/genie_diff_scanner/assets/lhagrid.py',ROOT/'reference/lhagrid.cxx',
            Path('/opt/homebrew/opt/lhapdf/lib/libLHAPDF.dylib'),Path('/opt/homebrew/share/LHAPDF/lhapdf.conf')]
    identity={str(p):sha(p) for p in source}; identity.update({r['path']:r['sha256'] for r in files.values()})
    idpath=out/'identity.json'
    if idpath.exists(): assert json.loads(idpath.read_text())==identity,'Source changed during resume'
    else: save(idpath,identity)
    if args.reuse_native:
        previous=args.reuse_native.resolve();old_identity=json.loads((previous/'identity.json').read_text())
        processing={str(Path(__file__)),str(ROOT/'src/genie_diff_scanner/assets/lhagrid.py')}
        assert {k:v for k,v in old_identity.items() if k not in processing}=={k:v for k,v in identity.items() if k not in processing}
        for p in previous.glob('native-*'):
            if not p.is_file():continue
            dest=out/p.name
            if dest.exists():assert sha(dest)==sha(p)
            else:shutil.copy2(p,dest)
        if not (out/'build.json').exists():
            old_build=json.loads((previous/'build.json').read_text())
            assert old_build['binary_sha256']==sha(previous/'lhagrid-native')
            shutil.copy2(previous/'lhagrid-native',out/'lhagrid-native')
            shutil.copy2(previous/'build.json',out/'build.json')
        save(out/'resume-origin.json',{'directory':str(previous),'native_identity_verified':True,'pure_results_reused':False})
    binary=out/'lhagrid-native'
    build=out/'build.json'
    if build.exists():
        assert json.loads(build.read_text())['binary_sha256']==sha(binary)
    else:
        flags=shlex.split(subprocess.check_output(['/opt/homebrew/bin/lhapdf-config','--cxxflags','--ldflags'],text=True))
        command=['clang++','-std=c++17','-O2',str(ROOT/'reference/lhagrid.cxx'),'-o',str(binary),*flags]
        print('Build LHAPDF-only observer',flush=True)
        subprocess.run(command,check=True,capture_output=True,text=True)
        save(build,{'command':command,'binary_sha256':sha(binary)})
    env={'HOME':str(Path.home()),'PATH':'/usr/bin:/bin','LHAPDF_DATA_PATH':str(Path(member['path']).parent.parent)+':/opt/homebrew/share/LHAPDF'}
    def native(rows,label):
        text=''.join(f'{x:.17g} {q:.17g} {int(f)}\n' for x,q,f in rows)
        ih=hashlib.sha256(text.encode()).hexdigest(); stem=out/('native-'+ih)
        result=stem.with_suffix('.json')
        if result.exists():
            old=json.loads(result.read_text()); assert old['input_sha256']==ih
            assert old['stdout_sha256']==sha(stem.with_suffix('.stdout'))
            print('Reuse native PDF checkpoint '+label,flush=True)
            data=[json.loads(line) for line in stem.with_suffix('.stdout').read_text().splitlines()]
        else:
            stem.with_suffix('.stdin').write_text(text)
            print(f'Native PDF {label}: {len(rows)} values',flush=True)
            done=subprocess.run([str(binary),'cteq6','0'],input=text,text=True,capture_output=True,env=env,timeout=90)
            stem.with_suffix('.stdout').write_text(done.stdout);stem.with_suffix('.stderr').write_text(done.stderr)
            done.check_returncode();data=[json.loads(line) for line in done.stdout.splitlines()]
            assert len(data)==len(rows)+1
            save(result,{'input_sha256':ih,'stdout_sha256':sha(stem.with_suffix('.stdout')),'rows':len(rows),'header':data[0]})
        assert len(data)==len(rows)+1
        assert data[0]['version']=='6.5.4' and data[0]['interpolator']=='logcubic' and data[0]['force_positive']==1
        return np.array(data[1:])[:,3]
    xs=np.asarray(grid.x); qs=np.asarray(grid.q2)
    flavors=np.asarray(grid.flavors).astype(int).tolist()+[0,-6,6]
    # Exact knot, neighboring IEEE points, and strict interior coordinates.
    points=[]
    for x in xs:
        for q in qs:points.append((x,q))
    for x in xs[1:-1]:
        for q in (qs[0], np.sqrt(qs[4]*qs[5]), qs[-1]):
            points.extend([(np.nextafter(x,0),q),(np.nextafter(x,1),q)])
    for q in qs[1:-1]:
        for x in (xs[0], np.sqrt(xs[4]*xs[5]), xs[-1]):
            points.extend([(x,np.nextafter(q,0)),(x,np.nextafter(q,np.inf))])
    for i in range(len(xs)-1):
        j=(i*7)%(len(qs)-1)
        points.append((np.exp(.63*np.log(xs[i])+.37*np.log(xs[i+1])),np.exp(.37*np.log(qs[j])+.63*np.log(qs[j+1]))))
    points=np.array(points); rows=[(x,q,f) for x,q in points for f in flavors]
    expected=native(rows,'knots-ULPs-interiors').reshape(len(points),len(flavors))
    prepared=lh.prepare(grid)
    evaluate=jax.jit(lambda x,q:jax.vmap(lambda f:lh.xfx_q2(prepared,f,x,q))(jnp.array(flavors)).T)
    actual=np.asarray(evaluate(points[:,0],points[:,1]))
    scale=np.maximum(np.max(abs(expected),axis=1,keepdims=True),1e-10)
    max_scaled=float(np.max(abs(actual-expected)/scale))
    # The exact x=1 table is zero. Native polynomial evaluation nonetheless
    # leaves ~1e-20 cancellation residues. Use its coefficient scale only at
    # this proven zero endpoint; every nonendpoint relative gate is unchanged.
    assert np.all(np.asarray(grid.values)[-1]==0.)
    endpoint=points[:,0]==float(grid.x[-1])
    coeff_scale=np.max(np.sum(abs(np.asarray(prepared.coefficients)[-1]),axis=-1),axis=0)
    stored_flavors=list(np.asarray(grid.flavors).astype(int))
    allowance=[]
    for flavor in flavors:
        pid=21 if flavor==0 else flavor
        allowance.append(64*np.finfo(float).eps*coeff_scale[stored_flavors.index(pid)] if pid in stored_flavors else 0.)
    allowance=np.array(allowance)
    absolute_budget=endpoint[:,None]*allowance[None,:]
    error=abs(actual-expected)
    assert np.all(error<=2e-12*scale+absolute_budget),(max_scaled,float(error.max()))
    nonendpoint_max_scaled=float(np.max((error/scale)[~endpoint]))
    endpoint_roundoff={'description':'Exact-zero x endpoint only:64eps times max_Q sumabs x-polynomial coefficients; empirical conservative roundoff allowance, not a rigorous libm bound.',
        'flavors':flavors,'absolute_allowances':allowance.tolist(),'max_actual_absolute':float(error[endpoint].max()),
        'nonendpoint_relative_gate':2e-12,'nonendpoint_max_scaled':nonendpoint_max_scaled}
    save(out/'endpoint-roundoff.json',endpoint_roundoff)
    print(f'Native PDF values passed: {len(rows)} points, scaled error {max_scaled:.3g}',flush=True)
    # Interior coordinate derivatives, including all Q intervals and x tails.
    interior=points[-(len(xs)-1):]; checks=[]
    z=jnp.log(interior)
    fn=lambda logpoints:evaluate(jnp.exp(logpoints[:,0]),jnp.exp(logpoints[:,1]))
    center=np.asarray(fn(z)); denom=np.maximum(np.max(abs(center),axis=1,keepdims=True),1e-10)
    for axis in (0,1):
        direction=jnp.zeros_like(z).at[:,axis].set(1.)
        ad=np.asarray(jax.jvp(fn,(z,),(direction,))[1])
        knots=np.log(xs if axis==0 else qs)
        coordinates=np.asarray(z)[:,axis]
        index=np.searchsorted(knots,coordinates,side='right')-1
        distance=np.minimum(coordinates-knots[index],knots[index+1]-coordinates)
        assert np.all(distance>0)
        # Within one unclipped cell the native function is cubic in either
        # logarithmic coordinate. A five-point stencil cancels that cubic
        # truncation exactly; tiny two-point steps needlessly amplify roundoff.
        for fraction in (.02,.005):
            step=fraction*distance
            pair={}
            for sign in (-2,-1,1,2):
                moved=np.asarray(jnp.exp(z+sign*jnp.asarray(step)[:,None]*direction))
                rr=[(x,q,f) for x,q in moved for f in flavors]
                pair[sign]=native(rr,f'coordinate-{axis}-{fraction}-{sign}').reshape(len(moved),len(flavors))
            fd=(pair[-2]-8*pair[-1]+8*pair[1]-pair[2])/(12*step[:,None])
            error=float(np.max(abs(fd-ad)/denom)); checks.append({'axis':axis,'stencil':'five_point_inside_log_cell','fraction_of_nearest_log_knot':fraction,'log_steps':step.tolist(),'max_scaled':error})
            save(out/'progress.json',checks);assert error<2e-7,checks[-1]
            print(f'Native PDF derivative passed axis{axis}, fraction{fraction}, maxscaled{error:.5g}',flush=True)
    test=subprocess.run([str(ROOT/'.venv/bin/python'),'-m','pytest','-q','tests/test_lhagrid.py'],cwd=ROOT,capture_output=True,text=True)
    (out/'tests.stdout').write_text(test.stdout);(out/'tests.stderr').write_text(test.stderr);test.check_returncode()
    assert identity=={p:sha(p) for p in identity}
    save(out/'summary.json',{'passed':True,'value_count':len(rows),'max_scaled':max_scaled,'derivative_checks':checks,
        'grid_shape':list(grid.values.shape),'native_version':'6.5.4','identity':identity,'test_output':test.stdout,'endpoint_roundoff':endpoint_roundoff,
        'scope':'Single-subgrid cteq6 central with resolved ForcePositive1, logcubic, in-grid only; no extrapolation, multi-subgrid, alpha_s, HEDIS or NLO qualification.'})
    print('Bounded LHAPDF reader campaign passed',flush=True)


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(15):print('LHAPDF reader waiting/running; native vectors checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('LHAPDF reader waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
    finally:stop.set()
