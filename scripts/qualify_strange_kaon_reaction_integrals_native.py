"""Fresh native-density projection and six-XML FD for one refined NN rule.

Reuses the accepted actual-factory density observer, never its stochastic
Integral. Native observations are compressed once; scalar/FD readbacks always
recompute from saved observations and independently regenerated pure weights.
"""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import shutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from direct_native_campaign import DirectCampaign, configuration_snapshot
from genie_diff_scanner.inventory.native import verify_nominal_xml_precedence
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(path,data):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def verify_loaded_images(images, snapshot):
    """Compare a saved actual-image map before any cached vector is reused."""
    current={p:sha(p) for p in images if Path(p).is_file()}
    if snapshot.exists():
        if json.loads(snapshot.read_text())!=current:
            raise ValueError('Loaded native image membership/content changed; cached vectors cannot be reused')
    else:
        save(snapshot,current)
    return current


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pure',required=True)
    parser.add_argument('--order',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    pure=Path(args.pure).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    state={'unit':'preflight'};stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('Reaction full-support native:',state['unit'],';each XML vector atomically checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        import jax
        jax.config.update('jax_enable_x64',True)
        import numpy as np
        from genie_diff_scanner.models import strange_kaon as density,strange_kaon_reaction_integrals as model
        fixture=json.loads((pure/'inputs.json').read_text());pi=json.loads((pure/'identity.json').read_text())
        assert all(sha(p)==h for p,h in pi['sources'].items())
        refinement=json.loads((pure/'comparison.json').read_text())
        assert refinement['passed'] and refinement['componentwise_refinement_pair']
        independent=json.loads((pure.parent/'numpy-pure-readback-v1/result.json').read_text())
        assert independent['passed'] and independent['source_identity']==pi
        order=tuple(map(int,args.order.split(',')));assert order==tuple(refinement['orders'][-1])
        assert all(x%2==0 for x in order) and tuple(refinement['orders'][-2])==tuple(x//2 for x in order), 'The declared qualifying pair doubles every axis'
        geometry=ROOT/'audit/full-port-execution-2026-10-31/strange-kaon-reaction-integrals/geometry-v1/result.json'
        g=json.loads(geometry.read_text());assert g['passed'] and all(sha(p)==h for p,h in g['sources'].items())
        rulefile=pure/('rule-'+'-'.join(map(str,order))+'.npz');rulemeta=json.loads(rulefile.with_suffix('.json').read_text());assert sha(rulefile)==rulemeta['sha256']
        data=np.load(rulefile);c=density.Constants(*fixture['constants'])
        opts=dict(reaction=fixture['reaction'],hit_mass=fixture['hit_mass'],lepton_mass=fixture['lepton_mass'],constants=c,
                  momentum_order=order[0],angular_order=order[1],kaon_order=order[2])
        points,weights,_=model.rule(2.,**opts);points=np.asarray(points);weights=np.asarray(weights)
        np.testing.assert_array_equal(points,data['points']);np.testing.assert_array_equal(weights,data['weights'])
        np.testing.assert_allclose(weights@data['azimuth_values'],data['value'],rtol=3e-15)
        np.testing.assert_allclose(weights@data['azimuth_jacobian'],data['jacobian'],rtol=3e-14)
        buildpath=ROOT/'audit/full-port-execution-2026-10-31/strange-kaon/build-v1/result.json';build=json.loads(buildpath.read_text())
        assert build['passed'] and sha(build['binary_path'])==build['binary_sha256']
        assert all(sha(p)==h for p,h in build['sources'].items())
        identity=dict(sources={**pi['sources'],str(Path(__file__)):sha(__file__)},pure_rule=str(rulefile),pure_rule_sha256=sha(rulefile),
            refinement_sha256=sha(pure/'comparison.json'),independent_rule_sha256=sha(pure.parent/'numpy-pure-readback-v1/result.json'),geometry_sha256=sha(geometry),order=order,
            gates=pi['gates'],profile=f"{fixture['reaction']} C12 +14 E2 full support; matched owning density quadrature; NO native Integral")
        # Normalize tuple before exact JSON comparison on resume.
        identity=json.loads(json.dumps(identity))
        if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_text())==identity
        else:save(out/'identity.json',identity)
        native=DirectCampaign(out/'runtime',Path(build['binary_path']),list(map(Path,build['sources'])),
            genie=Path('/Users/pbarham/opt/genie-dev'),native_profile=identity['profile'],timeout=180)
        active=weights!=0;indices=np.flatnonzero(active);phase=np.asarray([0.,2*np.pi/3,4*np.pi/3])
        request_path=out/'nodes.txt'
        # The shared input file is only a transient observer protocol. Canonical
        # coordinates/weights remain the hash-bound compressed pure rule.
        with request_path.open('w') as stream:
            for i in indices:
                tl,tk,ct=points[i]
                for phi in phase:stream.write(f"1000060120 14 {dict(NN=1,NP=2,PP=3)[fixture['reaction']]} 2 {tl:.17g} {tk:.17g} {ct:.17g} {phi:.17g} 0\n")
        request_hash=sha(request_path);rows=len(indices)*3
        vector=np.asarray(data['vector']);scales=np.asarray(data['scales']);jac=np.asarray(data['jacobian']);reference=float(data['value'])
        loaded_hashes=None
        def observe(name,parameters):
            nonlocal loaded_hashes
            state['unit']='waiting/running '+name
            meta=out/(name+'.json');array=out/(name+'.npz')
            with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                assert configuration_snapshot(native.genie,native.tune)==native.identity['configuration_namespace']
                if meta.exists():
                    receipt=json.loads(meta.read_text());assert receipt['parameters']==parameters and receipt['request_sha256']==request_hash and sha(array)==receipt['sha256']
                    header=receipt['header'];observed=np.load(array)['density']
                    assert observed.shape==(len(indices),3) and np.isfinite(observed).all()
                    print('Verified native observation checkpoint',name,flush=True)
                else:
                    raw=out/(name+'.partial.jsonl');log=out/(name+'.log')
                    if raw.exists():raise RuntimeError('Incomplete native output preserved; use a fresh versioned output directory or inspect it before resuming')
                    command=[str(native.binary),'SK',str(request_path),str(raw)]+[f'{k}={v:.17g}' for k,v in sorted(parameters.items())]
                    started=time.monotonic()
                    with log.open('w') as stream:
                        child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                        try:code=child.wait(timeout=180)
                        except subprocess.TimeoutExpired:child.kill();child.wait();raise
                    if code:raise RuntimeError(f'Native observer exited {code}; preserved {raw}')
                    observed=np.empty((len(indices),3));count=0
                    with raw.open() as stream:
                        header=json.loads(next(stream))
                        for line in stream:
                            row=json.loads(line)
                            assert row['finite'] and row['valid_process'] and row['valid_kinematics'] and row['N']==6 and row['Z']==6
                            assert row['hit_mass']==fixture['hit_mass'] and row['lepton_mass']==fixture['lepton_mass']
                            observed.flat[count]=row['value'];count+=1
                    assert count==rows and np.isfinite(observed).all()
                    tmp=out/(name+'.tmp.npz');np.savez_compressed(tmp,density=observed);tmp.replace(array)
                    receipt=dict(parameters=parameters,request_sha256=request_hash,sha256=sha(array),header=header,
                        native_rows=rows,seconds=time.monotonic()-started,command=command)
                    save(meta,receipt)
                    raw.unlink() # Successful observations have one canonical compressed copy.
                verify_nominal_xml_precedence(native.genie,native.tune,header['resolved_xml'])
                assert header['constants']==fixture['constants']
                for k in density.KEYS:
                    assert float(header['registry'][k]['value'])==parameters[k],(name,k,'consumer registry readback')
                images=header['loaded_images']
                if loaded_hashes is None:
                    loaded_hashes=verify_loaded_images(images,out/'loaded-images.json')
                else:assert set(loaded_hashes)=={p for p in images if Path(p).is_file()}
                # Recompute the scalar from observations on every cache hit.
                projected=(2*np.pi/3)*np.sum(observed,axis=1)
                scalar=float(weights[indices]@projected)
                assert np.isfinite(scalar)
            time.sleep(2)
            print('Native vector complete',name,scalar,flush=True)
            return scalar,projected
        nominal=dict(zip(density.KEYS,map(float,vector)))
        value,projected=observe('nominal',nominal)
        point_denom=np.maximum(abs(data['azimuth_values'][indices]),abs(reference)*1e-12)
        point_error=float(np.max(abs(projected-data['azimuth_values'][indices])/point_denom))
        value_error=abs(value-reference)/abs(reference)
        assert value_error<2e-7 and point_error<2e-7,(value_error,point_error)
        checks=[]
        for index,key in enumerate(density.KEYS):
            for fraction in (1e-3,2.5e-4):
                step=fraction*scales[index];values=[]
                for multiplier in (-2,-1,1,2):
                    p=dict(nominal);p[key]=float(vector[index]+multiplier*step)
                    v,_=observe(f'xml-{index}-h{fraction:g}-m{multiplier:+d}',p);values.append(v)
                derivative=(values[0]-8*values[1]+8*values[2]-values[3])/(12*step)
                error=float(abs(derivative-jac[index])*scales[index]/abs(reference))
                row=dict(key=key,step=float(step),fraction=fraction,native_derivative=float(derivative),pure_derivative=float(jac[index]),scaled_error=error)
                save(out/f'fd-{index}-{fraction:g}.json',row);checks.append(row)
                assert error<3e-6,row
        assert all(sha(p)==h for p,h in identity['sources'].items())
        assert loaded_hashes is not None and all(sha(p)==h for p,h in loaded_hashes.items())
        request_path.unlink()
        save(out/'summary.json',dict(passed=True,profile=identity['profile'],native_vectors=49,native_rows_per_vector=rows,
            value=float(value),pure_value=reference,native_value_error=value_error,point_error=point_error,
            max_scaled_six_FD=max(x['scaled_error'] for x in checks),checks=checks,
            full_tune_qualified=False,all_reactions_complete=False,native_Integral_compared=False))
        print('Reaction full-support matched native projection and all-six two-step FD passed',flush=True)
    except Exception:
        save(out/'failure.json',dict(state=state,traceback=traceback.format_exc()));raise
    finally:stop.set()


if __name__=='__main__':main()
