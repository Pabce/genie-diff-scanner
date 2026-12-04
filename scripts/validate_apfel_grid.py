#!/usr/bin/env python3
"""Native locked APFEL grid and interpolation checks; no SF qualification."""
import argparse, fcntl, hashlib, json, os, subprocess, threading, time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import apfel_grid as g

ROOT=Path(__file__).resolve().parents[1]
APFEL=ROOT/'out/reference-deps/apfel-3.1.1'
SOURCE=ROOT/'out/external-sources/apfel-72bf6ec7c72c923dd2115f2a98c6f593f9c91d2a/src'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')


def main(lock):
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'src/genie_diff_scanner/models/apfel_grid.py',ROOT/'tests/test_apfel_grid.py',ROOT/'reference/apfel_interpolants.f',APFEL/'lib/libAPFEL.a']
    files += [SOURCE/p for p in ('Evolution/initGrid.f','Evolution/initParameters.f','Evolution/SetGridParameters.f','Evolution/SetNumberOfGrids.f','Evolution/interpolants.f','commons/grid.h','commons/lock.h')]
    identity={str(p):sha(p) for p in files}
    if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_text())==identity
    else:save(out/'identity.json',identity)
    binary=out/'interpolants-native'
    if (out/'build.json').exists():assert json.loads((out/'build.json').read_text())['binary_sha256']==sha(binary)
    else:
        command=['/opt/homebrew/bin/gfortran','-O2','-I'+str(SOURCE/'commons'),str(ROOT/'reference/apfel_interpolants.f'),str(APFEL/'lib/libAPFEL.a'),'-lc++','-o',str(binary)]
        run=subprocess.run(command,text=True,capture_output=True);(out/'build.log').write_text(run.stdout+run.stderr);run.check_returncode()
        save(out/'build.json',dict(command=command,binary_sha256=sha(binary),linked_libraries=subprocess.check_output(['otool','-L',str(binary)],text=True)))
    native_grid=ROOT/'audit/full-port-execution-2026-10-31/hedis/apfel-grid-observer-v3'
    old=json.loads((native_grid/'summary.json').read_text());grid_checks=[]
    assert old['sources']=={p:sha(p) for p in old['sources']}
    for profile in old['profiles']:
        path=ROOT/profile['receipt'];assert sha(path)==profile['sha256'];payload=json.loads(path.read_text())
        x=profile['x_min'];t=g.prepare(x);r=g.construct(x,t)
        assert [sum(t.join_counts)-1,*t.intervals]==profile['nin'];assert bool(r.valid),(x,t)
        native=[np.asarray([v for gi,i,v in payload['knots'] if gi==k]) for k in range(4)]
        arrays=[np.asarray(r.joined),*[np.asarray(a) for a in r.subgrids]]
        error=max(float(np.max(abs(a-b)/abs(b))) for a,b in zip(arrays,native));assert error<5e-13,error
        grid_checks.append(dict(x=x,topology=repr(t),max_relative=error,gradient_defined=bool(r.gradient_defined),receipt=str(path),sha256=sha(path)))
        print('Native grid comparison passed',x,error,flush=True)
    save(out/'grids.json',grid_checks)
    xmin=1.07e-6;t=g.prepare(xmin);nominal=g.construct(xmin,t);assert bool(nominal.gradient_defined)
    grids=[np.asarray(nominal.joined),*[np.asarray(a) for a in nominal.subgrids]]
    ns=[sum(t.join_counts)-1,*t.intervals];degrees=[5,3,5,5]
    rows=[];interior=[];widths=[]
    for gi,(knots,n,degree) in enumerate(zip(grids,ns,degrees)):
        for i in range(0,n,3):
            center=float(np.sqrt(knots[i]*knots[i+1]));width=float(np.log(knots[i+1]/knots[i]))
            for beta in range(max(0,i-1),min(n,i+degree+1)+1):
                rows.append((gi,beta,center));interior.append((gi,beta,center));widths.append(width)
        for i in range(0,n+1,3):
            for beta in range(max(0,i-1),min(n,i+degree+1)+1):rows.append((gi,beta,float(knots[i])))
    rows=np.asarray(rows);interior=np.asarray(interior);widths=np.asarray(widths)
    def evaluate(xmin,points):
        r=g.construct(xmin,t);result=[]
        for gi in range(4):
            selected=np.where(points[:,0]==gi)[0];beta=jnp.asarray(points[selected,1],dtype=jnp.int32);x=jnp.asarray(points[selected,2])
            if gi==0:value=g.joined_weight(r.joined,5,beta,x)
            else:value=g.weight(r.subgrids[gi-1],r.steps[gi-1],degrees[gi],beta,x)
            result.append(value)
        return jnp.concatenate(result)
    def native(xmin,points,label):
        text=''.join(f'{int(gi)} {int(beta)} {x:.17g}\n' for gi,beta,x in points)
        key=hashlib.sha256((repr(float(xmin))+'\n'+text).encode()).hexdigest();stem=out/('native-'+key)
        if stem.with_suffix('.json').exists():
            record=json.loads(stem.with_suffix('.json').read_text());assert record['stdin_sha256']==sha(stem.with_suffix('.stdin'));assert record['stdout_sha256']==sha(stem.with_suffix('.stdout'))
            assert record['xmin']==float(xmin) and stem.with_suffix('.stdin').read_text()==text
            lines=stem.with_suffix('.stdout').read_text().splitlines()
        else:
            stem.with_suffix('.stdin').write_text(text)
            run=subprocess.run([str(binary),repr(float(xmin))],input=text,text=True,capture_output=True,env=dict(HOME=str(Path.home()),PATH='/usr/bin:/bin'),timeout=60)
            stem.with_suffix('.stdout').write_text(run.stdout);stem.with_suffix('.stderr').write_text(run.stderr);run.check_returncode();lines=run.stdout.splitlines()
            save(stem.with_suffix('.json'),dict(xmin=float(xmin),stdin_sha256=sha(stem.with_suffix('.stdin')),stdout_sha256=sha(stem.with_suffix('.stdout')),rows=len(points)))
        assert json.loads(lines[0])['nin']==ns;assert len(lines)==len(points)+1
        print('APFEL interpolation checkpoint',label,len(points),flush=True)
        return np.asarray([float(line) for line in lines[1:]])
    expected=native(xmin,rows,'values');actual=np.asarray(evaluate(xmin,rows));value_error=float(np.max(abs(actual-expected)/np.maximum(abs(expected),1)))
    np.savez_compressed(out/'values.npz',points=rows,native=expected,pure=actual);assert value_error<5e-12,value_error
    checks=[]
    def release():
        fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2);fcntl.flock(lock,fcntl.LOCK_EX)
    release()
    # Grid-coordinate derivatives hold physical query positions fixed.
    ad_grid=np.asarray(jax.jacfwd(lambda z:evaluate(jnp.exp(z),interior))(np.log(xmin)))
    for fraction in (5e-4,1.25e-4):
        pair={s:native(xmin*np.exp(s*fraction),interior,f'xmin-{fraction}-{s}') for s in (-2,-1,1,2)}
        fd=(pair[-2]-8*pair[-1]+8*pair[1]-pair[2])/(12*fraction)
        error=float(np.max(abs(fd-ad_grid)/np.maximum(abs(ad_grid),1)))
        checks.append(dict(axis='logxmin',fraction=fraction,max_scaled=error));save(out/'progress.json',checks);assert error<2e-7,checks[-1];release()
    # Query derivatives are scaled by the local log-cell width.
    ad_x=[]
    for gi in range(4):
        ids=np.where(interior[:,0]==gi)[0];beta=jnp.asarray(interior[ids,1],dtype=jnp.int32);x=jnp.asarray(interior[ids,2]);width=jnp.asarray(widths[ids])
        def fn(z):
            query=x*jnp.exp(z*width)
            if gi==0:return g.joined_weight(nominal.joined,5,beta,query)
            return g.weight(nominal.subgrids[gi-1],nominal.steps[gi-1],degrees[gi],beta,query)
        ad_x.extend(np.asarray(jax.jacfwd(fn)(0.)))
    ad_x=np.asarray(ad_x)
    for fraction in (.005,.00125):
        pair={}
        for s in (-2,-1,1,2):
            points=interior.copy();points[:,2]*=np.exp(s*fraction*widths);pair[s]=native(xmin,points,f'x-{fraction}-{s}')
        fd=(pair[-2]-8*pair[-1]+8*pair[1]-pair[2])/(12*fraction)
        error=float(np.max(abs(fd-ad_x)/np.maximum(abs(ad_x),1)))
        checks.append(dict(axis='logx/cell',fraction=fraction,max_scaled=error));save(out/'progress.json',checks);assert error<2e-7,checks[-1];release()
    np.savez_compressed(out/'derivatives.npz',points=interior,widths=widths,ad_logxmin=ad_grid,ad_logx_cell=ad_x)
    test=subprocess.run([str(ROOT/'.venv/bin/python'),'-m','pytest','-q','tests/test_apfel_grid.py'],cwd=ROOT,text=True,capture_output=True)
    (out/'tests.stdout').write_text(test.stdout);(out/'tests.stderr').write_text(test.stderr);test.check_returncode()
    assert identity=={p:sha(p) for p in identity}
    save(out/'summary.json',dict(passed=True,grid_profiles=grid_checks,interpolation_values=len(rows),maximum_scaled=value_error,derivative_checks=checks,sources=identity,tests=test.stdout,scope='Locked-grid construction and interpolation only; no NLO SF or tune qualification'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(15):print('APFEL live grid campaign waiting/running; native vectors checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);main(lock)
    finally:stop.set()
