#!/usr/bin/env python3
"""Source/runtime-locked Coulomb potential values and all active XML controls.

The direct native vcr numerical policy is reported separately. Qualification
uses a refined split projection of the linked native integrand, not agreement
with a loose adaptive approximation by construction.
"""
import argparse,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_coulomb as c
from genie_diff_scanner.models.nuclear_general import Target,density
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from validate_nuclear_histogram_quadrature import slot,save
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
AUDIT=ROOT/'audit/full-port-execution-2026-10-31'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_xml_namespace(root, locked):
    """Reject added/removed XML candidates before native use or cached resume."""
    root=Path(root)
    expected={str(Path(p)) for p in locked if Path(p).suffix=='.xml' and Path(p).is_relative_to(root)}
    current={str(p) for p in root.rglob('*.xml') if p.is_file()}
    if current!=expected:
        raise RuntimeError('Native XML namespace changed: added='+repr(sorted(current-expected))+' removed='+repr(sorted(expected-current)))
    return sorted(current)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native',type=Path);args=ap.parse_args();out=args.output.resolve()
    build_path=ROOT/'out/reference/nuclear-coulomb-build.json';build=json.loads(build_path.read_text());binary=ROOT/'out/reference/nuclear_coulomb'
    assert sha(binary)==build['binary_sha256'];assert all(sha(p)==v for p,v in build['sources'].items())
    runtime=json.loads((AUDIT/'nuclear-qel-local/qualification-v1/identity.json').read_text())
    external={p:v for group in ('xml','pdg') for p,v in runtime[group].items()}
    external.update({str(GENIE/p):sha(GENIE/p) for p in ('src/Physics/QuasiElastic/XSection/NievesQELCCPXSec.cxx','src/Physics/QuasiElastic/XSection/NievesQELCCPXSec.h','src/Physics/NuclearState/NuclearUtils.cxx','src/Framework/Conventions/Constants.h','src/Framework/Conventions/Units.h')})
    assert all(sha(p)==v for p,v in external.items())
    verify_xml_namespace(GENIE/'config',external)
    paths=[Path(__file__),build_path,ROOT/'src/genie_diff_scanner/models/nuclear_coulomb.py',ROOT/'src/genie_diff_scanner/models/nuclear_general.py',ROOT/'src/genie_diff_scanner/numerics/moving_boundary.py',ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'uv.lock']
    cases=[(a,z,r) for a,z in ((4,2),(12,6),(40,18),(56,26),(208,82)) for r in (0.,.4,1.3,20.)]
    profiles=[('VertexGenerator',.7),('VertexGenerator',1.4),('Nieves',.7)]
    identity={'files':{str(p):sha(p) for p in paths},'external':external,'build':build,'cases':cases,'profiles':profiles,'jax':jax.__version__,'numpy':np.__version__,
       'rules':[128,256],'gates':{'value_relative':2e-11,'gradient_refinement_scaled':2e-10,'xml_fd_scaled':5e-7,'integrand_absolute':1e-13},
       'scope':'Nieves isolated nuclear Coulomb potential; raw kernel gradient status remains unqualified; split native integrand projection reference; no cross-section closure'}
    identity=json.loads(json.dumps(identity))
    if out.exists():assert args.resume and json.loads((out/'identity.json').read_text())==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    reuse=args.reuse_native.resolve() if args.reuse_native else None
    if reuse:
        old=json.loads((reuse/'identity.json').read_text())
        assert old['build']==identity['build'] and old['external']==identity['external'] and old['cases']==identity['cases'] and old['profiles']==identity['profiles']
        save(out/'reuse-native-origin.json',{'identity_path':str(reuse/'identity.json'),'identity_sha256':sha(reuse/'identity.json'),'scope':'Only native outputs; all current pure rules and checks recomputed'})
    records=[];native_new=0;native_reused=0
    for ip,(mode,r0) in enumerate(profiles):
        dest=out/f'profile-{ip}';dest.mkdir(exist_ok=True);complete=dest/'summary.json'
        if complete.exists():
            rec=json.loads(complete.read_text());assert all(sha(p)==v for p,v in rec['files'].items());records.append(rec);continue
        def native(label,r0,scale,requested_cases=None):
            nonlocal native_new,native_reused
            requested_cases=cases if requested_cases is None else requested_cases
            request=dest/f'{label}.txt';output=dest/f'{label}.jsonl';receipt=dest/f'{label}.receipt.json'
            content=''.join(f'{a} {z} {r:.17g}\n' for a,z,r in requested_cases)
            if request.exists():assert request.read_text()==content
            else:request.write_text(content)
            command=[str(binary),str(request),str(output),mode,format(r0,'.17g'),format(scale,'.17g')]
            with slot(f'Coulomb {ip+1}/{len(profiles)} native {label}'):
                assert all(sha(p)==v for p,v in identity['files'].items())
                if not receipt.exists() and reuse and (reuse/f'profile-{ip}'/f'{label}.receipt.json').exists():
                    origin=reuse/f'profile-{ip}'/f'{label}.receipt.json';cached=json.loads(origin.read_text());old_request=Path(cached['command'][1]);old_output=Path(cached['command'][2])
                    assert cached['command'][0]==command[0] and cached['command'][3:]==command[3:]
                    assert old_request.read_text()==content and cached['request_sha256']==sha(old_request) and cached['output_sha256']==sha(old_output)
                    assert all(sha(p)==v for p,v in cached['images'].items())
                    assert not output.exists();shutil.copyfile(old_output,output)
                    save(receipt,{**cached,'command':command,'origin_receipt':str(origin),'origin_receipt_sha256':sha(origin),'actual_native_command':cached['command'],'copied_verified_native_only':True})
                if receipt.exists():
                    rec=json.loads(receipt.read_text());assert rec['command']==command and rec['request_sha256']==sha(request) and rec['output_sha256']==sha(output)
                    assert all(sha(p)==v for p,v in rec['images'].items());native_reused+=1
                else:
                    assert not output.exists(),'Preserve unreceipted native output'
                    start=time.monotonic()
                    with (dest/f'{label}.log').open('w') as log:process=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT)
                    assert process.returncode==0,'Inspect preserved native log'
                    meta=json.loads(output.read_text().splitlines()[0]);save(receipt,{'command':command,'request_sha256':sha(request),'output_sha256':sha(output),'seconds':time.monotonic()-start,'images':{p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}});native_new+=1
                meta,*rows=[json.loads(line) for line in output.read_text().splitlines()]
                assert meta['resolved_r0']==r0 and meta['resolved_scale']==scale and meta['resolved_mode']==mode
                assert len(rows)==len(requested_cases)
                for row,case in zip(rows,requested_cases):
                    assert (row['a'],row['z'],row['radius'])==case
                    assert all(s['status']==0 for s in row['split_projection'])
            time.sleep(2)
            return meta,rows
        meta,rows=native('nominal',r0,1.)
        p=c.Parameters(r0,1.,meta['alpha'],meta['hbarc'])
        boundary_cases=[(row['a'],row['z'],row['rmax']) for row in rows if row['radius']==0]
        _,boundary=native('exact-native-clamp',r0,1.,boundary_cases)
        with slot(f'Coulomb {ip+1} exact native clamp values'):
            boundary_rule=gauss_legendre(256)
            boundary_values=[float(c.potential(p,Target(a,z),radius,boundary_rule,mode=mode).total) for a,z,radius in boundary_cases]
            boundary_reference=np.array([row['split_projection'][-1]['value'] for row in boundary])
            boundary_error=float(np.max(abs(np.array(boundary_values)-boundary_reference)/np.maximum(abs(boundary_reference),1e-18)))
            assert boundary_error<2e-11
        time.sleep(2)
        reference=np.array([r['split_projection'][-1]['value'] for r in rows]);scales=np.maximum(abs(reference),1e-18)
        native_refine=max(abs(np.array([r['split_projection'][0]['value'] for r in rows])-reference)/scales)
        assert native_refine<2e-11
        rule_results=[]
        for order in (128,256):
            path=dest/f'pure-{order}.json'
            if path.exists():rule_results.append(json.loads(path.read_text()));continue
            with slot(f'Coulomb {ip+1} pure value/all-parameter gradient order{order}'):
                start=time.monotonic();rule=gauss_legendre(order)
                def values(x):
                    parameters=c.Parameters(*x)
                    return jnp.stack([c.potential(parameters,Target(a,z),radius,rule,mode=mode).total for a,z,radius in cases])
                value,jac=jax.jit(lambda x:(values(x),jax.jacfwd(values)(x)))(jnp.array(p));jax.block_until_ready((value,jac))
                rec={'order':order,'values':np.asarray(value).tolist(),'jacobian':np.asarray(jac).tolist(),'seconds':time.monotonic()-start}
                assert np.isfinite(value).all() and np.isfinite(jac).all();save(path,rec);rule_results.append(rec)
            time.sleep(2)
        fine=np.array(rule_results[-1]['values']);jac=np.array(rule_results[-1]['jacobian']);coarse=np.array(rule_results[0]['values']);coarse_jac=np.array(rule_results[0]['jacobian'])
        parameter_scales=np.maximum(abs(np.array(p)),.1)
        checks={'exact_native_clamp_value_relative':boundary_error,'value_relative':float(max(abs(fine-reference)/scales)),'pure_value_refinement_relative':float(max(abs(fine-coarse)/scales)),
                'gradient_refinement_scaled':float(np.max(abs(jac-coarse_jac)*parameter_scales/scales[:,None])),
                'native_projection_refinement_relative':float(native_refine),
                'native_default_vcr_relative':float(max(abs(np.array([row['native_vcr'] for row in rows])-reference)/scales))}
        assert checks['value_relative']<2e-11 and checks['pure_value_refinement_relative']<2e-11 and checks['gradient_refinement_scaled']<2e-10,checks
        point_error=0.
        for row in rows:
            rr=min(row['radius'],row['rmax']);target=Target(row['a'],row['z'])
            for x,expected in row['integrand_checks']:
                actual=float(target.z*density(x,target)*(x*x/rr if x<rr else x));point_error=max(point_error,abs(actual-expected))
        assert point_error<1e-13;checks['integrand_absolute']=point_error
        derivatives=[]
        for coordinate,key in enumerate(('NUCL-R0','CoulombScale')):
            for fraction in (1e-4,3e-5):
                step=fraction*parameter_scales[coordinate];values=[]
                for sign in (-1,1):
                    x=np.array(p);x[coordinate]+=sign*step
                    _,perturbed=native(f'{key}-h{fraction:g}-s{sign}',float(x[0]),float(x[1]))
                    values.append(np.array([row['split_projection'][-1]['value'] for row in perturbed]))
                fd=(values[1]-values[0])/(2*step);error=float(max(abs(fd-jac[:,coordinate])*parameter_scales[coordinate]/scales))
                check={'key':key,'step':step,'native_derivative':fd.tolist(),'analytic':jac[:,coordinate].tolist(),'scaled_error':error}
                save(dest/f'fd-{key}-h{fraction:g}.json',check);assert error<5e-7,check;derivatives.append(check);print({'profile':ip,'key':key,'step':step,'scaled_error':error},flush=True)
        record={'mode':mode,'r0':r0,'checks':checks,'xml_fd':derivatives,'files':{str(p):sha(p) for p in dest.iterdir() if p.suffix in ('.json','.jsonl','.txt')}}
        save(complete,record);records.append(record);save(out/'progress.json',{'completed':len(records),'required':len(profiles)})
    save(out/'summary.json',{'passed':True,'scope':identity['scope'],'profiles':records,'native_new':native_new,'native_reused':native_reused,'native_points':(len(cases)+5)*len(profiles),'native_xml_stencils':len(profiles)*4,'full_nieves_cross_section_qualified':False})
    print('Nieves Coulomb potential bounded qualification complete',flush=True)

if __name__=='__main__':main()
