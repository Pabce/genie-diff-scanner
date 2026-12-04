#!/usr/bin/env python3
"""Bitwise fullCC value/27-gradient bridge after an optional geometry extension."""
import fcntl,json,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Target,Current
from genie_diff_scanner.models import dis_native_total_integrals as di,dis_general,inelastic_phase_space
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import sha
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/dis-general'


def main():
    out=BASE/'full-CC-W-geometry-bridge-v1';out.mkdir(exist_ok=True)
    fixture=json.loads((BASE/'full-CC-standalone-v1/inputs.json').read_text())
    golden_path=BASE/'full-CC-xml-qualified-v1/nominal-coarse.json';golden=json.loads(golden_path.read_text())
    asset=Path(fixture['asset_path']);assert sha(asset)==fixture['asset_sha256'];grid=prepare(load(asset))
    old=BASE/'full-CC-xml-qualified-v2/dis_integrals.py';original=json.loads((BASE/'full-CC-xml-qualified-v2/processing-identity.json').read_text())
    assert sha(old)==original['sources']['src/genie_diff_scanner/models/dis_integrals.py']
    paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/dis_integrals.py',ROOT/'src/genie_diff_scanner/models/dis_native_total_integrals.py']
    identity={str(p.relative_to(ROOT)):sha(p) for p in paths}
    opts=dict(fixture['options']);opts['target']=Target(**opts['target']);opts['current']=Current(opts['current'])
    opts['constants']=dis_general.Constants(**opts['constants']);opts['phase_space']=inelastic_phase_space.Constants(**opts['phase_space'])
    p=fixture['parameters'];assert p==golden['request']['parameters'];qo,xo,panels=fixture['rule']
    fn=lambda par:di.integral(grid,par,fixture['energy'],q_order=qo,x_order=xo,log_panels=panels,**opts)
    started=time.monotonic();print('Computing fullCC default-rule source bridge',flush=True)
    value,gradient=jax.jit(jax.value_and_grad(fn))(p)
    np.testing.assert_array_equal(value,golden['value'])
    for c in p:
        for k in p[c]:np.testing.assert_array_equal(gradient[c][k],golden['gradient'][c][k])
    assert identity=={str(p.relative_to(ROOT)):sha(p) for p in paths}
    atomic_json(out/'summary.json',dict(passed=True,bit_exact=True,value=float(value),columns=sum(map(len,p.values())),seconds=time.monotonic()-started,
        sources=identity,previous_geometry_source_sha256=sha(old),golden_path=str(golden_path.relative_to(ROOT)),golden_sha256=sha(golden_path),
        scope='FullCC default coarse value and all27 gradients unchanged exactly; active W surfaces qualified separately'))
    print('FullCC default value/all27 gradients bit-identical',flush=True)


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('FullCC geometry bridge waiting/running; original scientific checkpoints preserved',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('FullCC geometry bridge waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
    finally:stop.set()
