#!/usr/bin/env python3
"""Check raw massless NLO coefficients against unchanged APFEL3.1.1."""
import argparse, fcntl, hashlib, json, subprocess, threading, time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import apfel_zm_coefficients as c
from validate_lhagrid import sha, save

ROOT=Path(__file__).resolve().parents[1]
APFEL=ROOT/'out/reference-deps/apfel-3.1.1'
SOURCE=ROOT/'out/external-sources/apfel-72bf6ec7c72c923dd2115f2a98c6f593f9c91d2a/src'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),ROOT/'scripts/validate_lhagrid.py',ROOT/'src/genie_diff_scanner/models/apfel_zm_coefficients.py',
             ROOT/'tests/test_apfel_zm_coefficients.py',ROOT/'reference/apfel_zm_coefficients.cxx',
             APFEL/'lib/libAPFEL.0.0.0.dylib',SOURCE/'DIS/ZeroMassCoefficientFunctions.f',SOURCE/'commons/ColorFactors.h',SOURCE/'commons/consts.h']
    identity={str(p):sha(p) for p in sources}
    if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_text())==identity
    else:save(out/'identity.json',identity)
    binary=out/'coefficients-native'
    if (out/'build.json').exists():assert json.loads((out/'build.json').read_text())['sha256']==sha(binary)
    else:
        command=['clang++','-std=c++17','-O2',str(ROOT/'reference/apfel_zm_coefficients.cxx'),'-L'+str(APFEL/'lib'),'-lAPFEL','-o',str(binary)]
        subprocess.run(command,check=True,capture_output=True,text=True)
        save(out/'build.json',dict(command=command,sha256=sha(binary)))
    env=dict(HOME=str(Path.home()),PATH='/usr/bin:/bin',DYLD_LIBRARY_PATH=str(APFEL/'lib'))
    images={}
    def native(points,label):
        source=''.join(f'{v:.17g}\n' for v in points);ih=hashlib.sha256(source.encode()).hexdigest();stem=out/('native-'+ih)
        if stem.with_suffix('.json').exists():
            r=json.loads(stem.with_suffix('.json').read_text());assert r['input_sha256']==ih and sha(stem.with_suffix('.stdin'))==ih
            assert r['stdout_sha256']==sha(stem.with_suffix('.stdout'))
            payload=[json.loads(line) for line in stem.with_suffix('.stdout').read_text().splitlines()]
        else:
            stem.with_suffix('.stdin').write_text(source)
            run=subprocess.run([str(binary)],input=source,capture_output=True,text=True,env=env,timeout=30)
            stem.with_suffix('.stdout').write_text(run.stdout);stem.with_suffix('.stderr').write_text(run.stderr);run.check_returncode()
            payload=[json.loads(line) for line in run.stdout.splitlines()]
            save(stem.with_suffix('.json'),dict(input_sha256=ih,stdout_sha256=sha(stem.with_suffix('.stdout')),rows=len(points),header=payload[0]))
        assert len(payload)==len(points)+1
        assert str(APFEL/'lib/libAPFEL.0.0.0.dylib') in payload[0]['loaded_images']
        for p in payload[0]['loaded_images']:
            if Path(p).is_file():images[p]=sha(p)
        print('APFEL coefficient checkpoint',label,len(points),flush=True)
        return np.asarray(payload[1:])
    points=np.unique(np.r_[np.geomspace(1e-12,.1,80),np.linspace(.1,.9,81),1-np.geomspace(1e-12,.1,80)])
    expected=native(points,'values');actual=np.asarray(jax.jit(c.coefficients)(points));scale=np.maximum(abs(expected),1.)
    value_error=float(np.max(abs(actual-expected)/scale));np.savez_compressed(out/'values.npz',x=points,native=expected,pure=actual)
    assert value_error<2e-12,value_error
    centers=np.unique(np.r_[np.geomspace(1e-4,.1,30),np.linspace(.1,.9,31),1-np.geomspace(1e-4,.1,30)])
    distance=np.minimum(centers,1-centers);ad=np.asarray(jax.jit(jax.vmap(jax.jacfwd(c.coefficients)))(centers));denom=np.maximum(abs(np.asarray(c.coefficients(centers))),1.)
    checks=[]
    for fraction in (.005,.00125):
        step=fraction*distance;pair={s:native(centers+s*step,f'FD-{fraction}-{s}') for s in (-2,-1,1,2)}
        fd=(pair[-2]-8*pair[-1]+8*pair[1]-pair[2])/(12*step[:,None]);error=float(np.max(abs(fd-ad)*distance[:,None]/denom))
        checks.append(dict(fraction=fraction,max_scaled=error));save(out/'progress.json',checks);assert error<2e-7,checks[-1]
    test=subprocess.run([str(ROOT/'.venv/bin/python'),'-m','pytest','-q','tests/test_apfel_zm_coefficients.py'],cwd=ROOT,capture_output=True,text=True)
    (out/'tests.stdout').write_text(test.stdout);(out/'tests.stderr').write_text(test.stderr);test.check_returncode()
    assert identity=={p:sha(p) for p in identity}
    save(out/'summary.json',dict(passed=True,scalar_values=len(points)*9,maximum_scaled=value_error,coordinate_derivatives=checks,
                                sources=identity,loaded_image_hashes=images,tests=test.stdout,arrays_sha256=sha(out/'values.npz'),
                                scope='Raw nine massless NLO coefficient pieces only; no convolution/evolution/SF/density/tune qualification'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(15):print('APFEL coefficient check waiting/running; native vectors checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('APFEL coefficient check waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
    finally:stop.set()
