#!/usr/bin/env python3
"""Checked Patton wrapper replay against source/runtime-verified native fixtures.

No new native processes. Each target/profile and derivative target is an atomic
checkpoint, with a separate shared compute slot and two-second handoff.
"""
import argparse,ast,contextlib,fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import cevns as c,cevns_integrals as checked
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.core.contracts import Status
ROOT=Path(__file__).resolve().parents[1]
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

@contextlib.contextmanager
def slot(label):
    print('Waiting for shared slot: '+label,flush=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);print('Running: '+label,flush=True)
        yield
    print('Checkpoint completed: '+label,flush=True);time.sleep(2)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--native',type=Path,default=ROOT/'audit/full-port-execution-2026-10-31/cevns/qualification-v5')
    args=parser.parse_args();os.chdir(ROOT);out=args.output.resolve();seed=args.native.resolve()
    prior=json.loads((seed/'identity.json').read_text());native_files={}
    for file,digest in prior['native'].items():
        if SHA(file)!=digest:raise RuntimeError('Native identity mismatch: '+file)
        native_files[file]=digest
    if SHA(ROOT/'out/reference/cevns')!=prior['binary']:raise RuntimeError('Native binary identity mismatch')
    for path in ('src/genie_diff_scanner/models/cevns.py','reference/cevns.cxx'):
        if SHA(ROOT/path)!=prior['sources'][path]:raise RuntimeError('Sealed source identity mismatch: '+path)
    old=subprocess.check_output(['git','show','3e68744:src/genie_diff_scanner/models/nuclear_general.py'],text=True)
    if hashlib.sha256(old.encode()).hexdigest()!=prior['sources']['src/genie_diff_scanner/models/nuclear_general.py']:raise RuntimeError('Historical nuclear source mismatch')
    names=('Target','density_parameters','density')
    extract=lambda s:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names}
    if extract(old)!=extract((ROOT/'src/genie_diff_scanner/models/nuclear_general.py').read_text()):raise RuntimeError('CEvNS nuclear dependency changed')
    receipts={};loaded={}
    for path in sorted(seed.glob('*.receipt.json')):
        receipt=json.loads(path.read_text());raw=path.with_name(path.name.replace('.receipt.json','.json'))
        if SHA(raw)!=receipt['sha256']:raise RuntimeError('Native output mismatch: '+str(raw))
        inp=raw.with_suffix('.txt')
        if SHA(inp)!=receipt['case']['input_sha256']:raise RuntimeError('Native input mismatch')
        receipts[str(path.relative_to(ROOT))]=SHA(path);receipts[str(raw.relative_to(ROOT))]=SHA(raw)
        for file,digest in receipt['loaded_images'].items():
            if file in loaded and loaded[file]!=digest:raise RuntimeError('Inconsistent native image: '+file)
            loaded[file]=digest
    for file,digest in loaded.items():
        if SHA(file)!=digest:raise RuntimeError('Loaded native image mismatch: '+file)
    paths=('src/genie_diff_scanner/models/cevns_integrals.py','src/genie_diff_scanner/models/cevns.py','src/genie_diff_scanner/models/nuclear_general.py','src/genie_diff_scanner/core/contracts.py','src/genie_diff_scanner/numerics/moving_boundary.py','scripts/validate_cevns_integrals.py','tests/test_cevns_integrals.py','uv.lock')
    identity={'source_hashes':{p:SHA(ROOT/p) for p in paths},'native_identity_sha256':SHA(seed/'identity.json'),'native_receipts':receipts,'loaded_images':loaded,'native_files_verified':len(native_files),'native_binary':prior['binary'],'nuclear_bridge':{'historical_commit':'3e68744','historical_sha256':prior['sources']['src/genie_diff_scanner/models/nuclear_general.py'],'ast_equal':list(names)},'jax':jax.__version__,'x64':True,'rules':{'moment':[512,1024],'transfer':[64,128]},'acceptance':{'value_rtol':1e-7,'moment_rtol':1e-8,'gradient_rtol':1e-6,'atol':0.},'native_comparison_gates':{'points':2e-8,'totals':2e-8,'upper_derivative_scaled':2e-6}}
    if out.exists():
        if not args.resume or json.loads((out/'identity.json').read_text())!=identity:raise RuntimeError('Fresh output or matching --resume required')
    else:out.mkdir(parents=True);write(out/'identity.json',identity)
    def data(name):return json.loads((seed/(name+'.json')).read_text())
    def parameters(r,u):return c.Parameters(u,r['gf'],r['hbarc'],r['radius_coefficient'])
    def assert_success(result):
        if not np.all(np.isin(np.asarray(result.value_status),[Status.OK,Status.PHYSICAL_ZERO])):raise AssertionError(('value acceptance',result.value_status))
        if not np.all(np.isfinite(np.asarray(result.errors))):raise AssertionError('Nonfinite accepted errors')
    def checkpoint(label,run):
        path=out/(label+'.json')
        if path.exists():print('Reusing verified identity checkpoint: '+label,flush=True);return json.loads(path.read_text())
        with slot(label):
            start=time.monotonic();value=run();value['seconds']=time.monotonic()-start;write(path,value)
        return value
    all_values=[];all_gradients=[]
    for a,z in ((4,2),(12,6),(40,18),(208,82)):
        for u in (10.,.2):
            def run(a=a,z=z,u=u):
                r=data(f'tight-{a}-{u}');p=parameters(r,u);target=Target(a,z)
                e=jnp.asarray([x['energy'] for x in r['points']]);q=jnp.asarray([x['q2'] for x in r['points']]);point_errors=[]
                for coordinate,key in (('Q2','dq2'),('TA','dta')):
                    value=jax.jit(lambda p:checked.assess_differential(p,target,r['mass'],e,q,coordinate=coordinate))(p)
                    assert_success(value.prediction);native=np.asarray([x[key] for x in r['points']])
                    error=np.max(np.abs(np.asarray(value.prediction.total)-native)/np.maximum(np.abs(native),1e-28));point_errors.append(float(error))
                    if error>2e-8:raise AssertionError(('native points',a,u,coordinate,error))
                total=jax.jit(lambda p,e:checked.assess_integral(p,target,r['mass'],e))
                totals=[]
                for row in r['points']:
                    if 'projection_total' not in row:continue
                    result=total(p,row['energy']);assert_success(result.prediction)
                    value=float(result.prediction.total);error=abs(value/row['projection_total']-1)
                    if error>2e-8:raise AssertionError(('native projection',a,u,error))
                    totals.append({'energy':row['energy'],'value':value,'native_projection':row['projection_total'],'relative_error':error,'density_error':float(result.density_error[0]),'transfer_error':float(result.transfer_error[0]),'moment_relative_changes':np.asarray(result.moment_relative_changes).tolist(),'gradient_status':int(result.prediction.gradient_status[0])})
                return {'a':a,'z':z,'upper':u,'point_records':len(r['points']),'max_point_error':max(point_errors),'totals':totals}
            all_values.append(checkpoint(f'value-{a}-{u}',run))
    for a,z in ((12,6),(40,18),(208,82)):
        def run(a=a,z=z):
            r=data(f'tight-{a}-0.2');p=parameters(r,.2);target=Target(a,z)
            fn=jax.jit(lambda p,e:checked.checked_upper_derivative(p,target,r['mass'],e))
            records=[]
            for i,e in enumerate((.01,.03,.2)):
                result=fn(p,e);assert_success(result.prediction)
                if int(result.status[0])!=Status.OK:raise AssertionError(('derivative acceptance',a,e,result.status))
                derivative=float(result.derivative[0]);value=float(result.prediction.total)
                comparisons=[]
                for step in (1e-4,3e-5):
                    pair=[data(f'upper-fd-{a}-{step}-{sign}') for sign in (-1,1)]
                    native=[next(x['projection_total'] for x in rr['points'] if 'projection_total' in x and abs(x['energy']-e)<1e-12) for rr in pair]
                    fd=(native[1]-native[0])/(2*step);error=abs(fd-derivative)/max(abs(derivative),abs(value)/.2,1e-26)
                    if error>2e-6:raise AssertionError(('native derivative',a,e,step,error))
                    comparisons.append({'step':step,'native_fd':fd,'scaled_error':error})
                records.append({'energy':e,'derivative':derivative,'refinement_error':float(result.errors[0]),'status':int(result.status[0]),'native_comparisons':comparisons})
            return {'a':a,'z':z,'upper':.2,'parameter':'nuclear-density-moment-gsl-upper-limit','records':records}
        all_gradients.append(checkpoint(f'gradient-{a}',run))
    def rejected():
        t=Target(208,82);p=c.Parameters()
        result=checked.assess_integral(p,t,193.7,.2,moment_order=16,q_order=32)
        zero=checked.assess_differential(p,t,193.7,.2,100.,moment_order=16)
        if int(result.prediction.value_status[0])!=Status.NONCONVERGED or int(zero.prediction.value_status[0])!=Status.NONCONVERGED:raise AssertionError('Unresolved moments incorrectly accepted')
        return {'underresolved_total_status':int(result.prediction.value_status[0]),'clamped_zero_status':int(zero.prediction.value_status[0]),'clamped_zero_value':float(zero.prediction.values[0]),'moment_relative_changes':np.asarray(result.moment_relative_changes).tolist()}
    reject=checkpoint('underresolved-rejection',rejected)
    result={'passed':True,'fresh_native_calls':0,'native_configurations_verified':len(list(seed.glob('*.receipt.json'))),'point_records':sum(x['point_records'] for x in all_values),'value_profiles':all_values,'active_xml_derivatives':all_gradients,'negative_control':reject,'scope':'Numerical acceptance of direct Patton fixture; estimates are not rigorous error bounds; only named upper XML coordinate receives derivative acceptance; native Integral/tune closure remain unqualified'}
    write(out/'summary.json',result);write(out/'seal.json',{'passed':True,'identity':SHA(out/'identity.json'),'summary':SHA(out/'summary.json'),'files':{str(p.relative_to(ROOT)):SHA(p) for p in sorted(out.glob('*.json')) if p.name!='seal.json'}})
    print(json.dumps({'passed':True,'native_processes':0,'profiles':len(all_values),'gradient_targets':len(all_gradients)}),flush=True)
if __name__=='__main__':main()
