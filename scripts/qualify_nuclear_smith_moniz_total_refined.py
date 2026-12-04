#!/usr/bin/env python3
"""Bounded SM total derivatives: refined all-coordinate AD and direct native FD.

All 42 FF/model controls have an explicit, conditional compositional bridge;
direct full-integral FD is reserved for all four nuclear/energy controls and
four representative FF/model types. Numerical status constancy is local, not
a globally parameter-independent statement. Every expensive phase yields.
"""
import argparse,contextlib,hashlib,json,os,subprocess,sys,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_smith_moniz as sm,nuclear_smith_moniz_total as model
from genie_diff_scanner.models.nuclear_general import Target
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_smith_moniz import verify_xml_namespace

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz-total'
GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())


def verified_files(files):
    """Accept only the proved exact-primal occupation/JVP source transition."""
    result_path=BASE.parent/'nuclear-smith-moniz/occupation-ad-bridge-v2/result.json'
    result=read(result_path);assert result['passed'] and result['no_native_calls']
    bridge=result['source_bridge'];assert bridge['exact_expanded_primal_AST']
    assert all(sha(p)==h for p,h in result['files'].items())
    for p,h in files.items():
        if sha(p)==h:continue
        assert p==bridge['source'] and h==bridge['before_sha256']
        assert sha(p)==bridge['after_sha256'] and sha(bridge['snapshot'])==h
    return {**{p:sha(p) for p in files},str(result_path):sha(result_path),
            **result['files']}


@contextlib.contextmanager
def active_limit(out,probe,rule,seconds):
    """Bound active compilation/execution, excluding time waiting for the lock."""
    def expired():
        save(out/f'timeout-probe{probe}-rule{rule}.json',dict(seconds=seconds,probe=probe,rule=rule,
             disposition='Active worker cap reached; saved rules retained; no numerical gate changed'))
        print(f'Active Smith-Moniz derivative worker exceeded {seconds}s; terminating and releasing lock',flush=True)
        os._exit(124)
    timer=threading.Timer(seconds,expired);timer.daemon=True;timer.start()
    try:yield
    finally:timer.cancel()


def inputs():
    seed=BASE/'native-refinement-v1';prior=read(seed/'identity.json')
    assert read(seed/'summary.json')['passed']
    prior={**prior,'files':verified_files(prior['files'])}
    assert all(sha(p)==h for p,h in prior['external'].items())
    verify_xml_namespace(GENIE/'config',prior['external'])
    rows=[];records=[]
    for probe in (14,-14):
        folder=seed/f'probe{probe}-rule1'
        comparison=read(folder/'comparison.json')
        assert comparison['identity']==sha(seed/'identity.json')
        assert all(sha(p)==h for p,h in comparison['files'].items())
        meta,row=map(json.loads,(folder/'native.jsonl').read_text().splitlines())
        rows.append(row);records.extend((folder/'native.jsonl',folder/'comparison.json'))
    parameters={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry')
                for k,v in meta[group].items() if k in sm.PARAMETER_KEYS}
    assert set(parameters)==set(sm.PARAMETER_KEYS)
    keys=tuple(parameters)
    kp=next(r['resolved_fermi_momentum'] for r in rows if r['probe']<0)
    kn=next(r['resolved_fermi_momentum'] for r in rows if r['probe']>0)
    er=rows[0]['resolved_binding_energy']
    assert all(r['resolved_binding_energy']==er for r in rows)
    nominal=np.asarray([parameters[k] for k in keys]+[kp,kn,er,8.])
    constants=sm.Constants(*(meta[k] for k in sm.Constants._fields))
    return prior,keys,nominal,rows,constants,records


def check_identity(identity):
    assert all(sha(p)==h for p,h in identity['files'].items())
    assert all(sha(p)==h for p,h in identity['build']['sources'].items())
    assert sha(identity['binary'])==identity['build']['binary_sha256']


def pure_worker(out,probe,rule):
    identity=read(out/'identity.json');check_identity(identity)
    prior,keys,nominal,rows,constants,_=inputs()
    assert nominal.tolist()==identity['nominal']
    row=next(r for r in rows if r['probe']==probe)
    spec=sm.Spec(Target(row['a'],row['z'],probe>0),probe)
    order=identity['orders'][rule]
    def prediction(x):
        medium=sm.Medium(*(row[k] for k in ('initial_mass','final_mass','target_mass','lepton_mass')),
                         x[-4] if probe<0 else x[-3],x[-2])
        return model.integral(dict(zip(keys,x[:len(keys)])),medium,spec,x[-1],row['residual_mass'],
                              constants=constants,q_order=order[0],nu_order=order[1],momentum_order=order[2])
    path=out/f'pure-probe{probe}-rule{rule}.json'
    with slot(f'Smith-Moniz total all46 partials probe{probe} order{order}'),active_limit(out,probe,rule,identity['worker_timeout_seconds']):
        check_identity(identity)
        if path.exists():
            record=read(path);assert record['identity']==sha(out/'identity.json')
        else:
            start=time.monotonic();x=jnp.asarray(nominal)
            result=jax.jit(prediction)(x)
            value=float(result.values[0]);status=int(result.value_status[0]);gradient_status=int(result.gradient_status[0])
            save(out/f'pure-probe{probe}-rule{rule}.value.json',dict(identity=sha(out/'identity.json'),value=value,
                 status=status,gradient_status=gradient_status,seconds=time.monotonic()-start))
            assert status==Status.OK and gradient_status==Status.UNQUALIFIED
            print('Nominal value checkpointed; compiling/evaluating all46 forward partials',flush=True)
            jac=np.asarray(jax.jit(jax.jacfwd(lambda x:prediction(x).values[0]))(x))
            np.savez_compressed(out/f'pure-probe{probe}-rule{rule}.arrays.npz',value=value,jacobian=jac)
            save(out/f'pure-probe{probe}-rule{rule}.finite.json',dict(shape=list(jac.shape),nonfinite=[k for k,v in zip(identity['coordinates'],jac) if not np.isfinite(v)]))
            assert jac.shape==(46,) and np.isfinite(jac).all()
            record=dict(identity=sha(out/'identity.json'),probe=probe,order=order,value=value,
                        value_status=status,gradient_status=gradient_status,jacobian=jac.tolist(),
                        seconds=time.monotonic()-start)
            save(path,record)
        print({'probe':probe,'order':order,'seconds':record['seconds'],'partials':46},flush=True)


def native(out,identity,keys,rows,x,key,label):
    # The first kf_p coordinate was independently computed in the preserved
    # numerical-order diagnostic. Keep its actual command/paths unchanged.
    if key=='kf_p':
        diagnostic=BASE/'derivative-native-refinement-v1'
        summary=read(diagnostic/'summary.json');assert summary['diagnostic_complete']
        assert all(c['passes_existing_gate'] for c in summary['checks'] if c['order']==2048)
        suffix=label.split('-h',1)[1];folder=diagnostic/('order2048-h'+suffix)
        receipt=read(folder/'native.receipt.json');request=folder/'request.txt';output=folder/'native.jsonl'
        content=''.join(' '.join(map(str,[r['a'],r['z'],r['probe'],x[-1],1,2048,32]))+'\n' for r in rows)
        command=[identity['binary'],str(request),str(output),'FermiMomentumTable=SuSA','RFG-UseParametrization=0',f'KF@1000060120:p={x[-4]}']
        assert request.read_text()==content and receipt['command']==command
        assert sha(request)==receipt['request_sha256'] and sha(output)==receipt['output_sha256']
        assert all(sha(p)==h for p,h in receipt['images'].items());check_identity(identity)
        meta,*native_rows=map(json.loads,output.read_text().splitlines())
        assert len(native_rows)==2 and meta['table_entries']['1000060120']==[x[-4],x[-3]]
        for r,base in zip(native_rows,rows):
            assert r['probe']==base['probe'] and r['resolved_binding_energy']==x[-2] and r['energy']==x[-1]
            assert r['resolved_fermi_momentum']==x[-4 if r['probe']<0 else -3]
        return np.asarray([r['value'] for r in native_rows]),[request,output,folder/'native.receipt.json',diagnostic/'summary.json']
    folder=out/label;folder.mkdir(exist_ok=True)
    request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'native.receipt.json'
    content=''.join(' '.join(map(str,[r['a'],r['z'],r['probe'],x[-1],1,identity['native_order'][0],identity['native_order'][1]]))+'\n' for r in rows)
    if request.exists():assert request.read_text()==content
    else:request.write_text(content)
    settings={'FermiMomentumTable':'SuSA','RFG-UseParametrization':0}
    if key in keys:settings[key]=x[keys.index(key)]
    elif key in ('kf_p','kf_n'):settings['KF@1000060120:'+key[-1]]=x[-4 if key=='kf_p' else -3]
    elif key=='binding':settings['RFG-NucRemovalE@Pdg=1000060120']=x[-2]
    command=[identity['binary'],str(request),str(output)]+[f'{k}={v}' for k,v in settings.items()]
    with slot('Smith-Moniz total native '+label):
        check_identity(identity)
        if receipt.exists():
            r=read(receipt)
            assert r['command']==command and sha(request)==r['request_sha256'] and sha(output)==r['output_sha256']
            assert all(sha(p)==h for p,h in r['images'].items())
        else:
            assert not output.exists();start=time.monotonic()
            with (folder/'native.log').open('w') as log:
                run=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=180)
            run.check_returncode();meta=json.loads(output.read_text().splitlines()[0])
            save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),
                             seconds=time.monotonic()-start,images={p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}))
        meta,*native_rows=map(json.loads,output.read_text().splitlines())
        assert len(native_rows)==len(rows) and meta['fermi_table_name']=='SuSA' and not meta['table_fallback_allowed']
        assert not meta['utility_registry']['RFG-UseParametrization']['value']
        resolved={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry')
                  for k,v in meta[group].items() if k in keys}
        assert all(resolved[k]==x[i] for i,k in enumerate(keys))
        for base,r in zip(rows,native_rows):
            assert r['a']==base['a'] and r['z']==base['z'] and r['probe']==base['probe']
            assert r['energy']==x[-1] and r['mode']==1 and r['valid_process'] and not r['owning_native_integral']
            assert [r['qorder'],r['nuorder']]==identity['native_order']
            assert r['resolved_fermi_momentum']==x[-4 if r['probe']<0 else -3]
            assert r['resolved_binding_energy']==x[-2]
            for name in ('initial_mass','final_mass','target_mass','lepton_mass','residual_mass','species_count'):
                assert r[name]==base[name]
            node=np.asarray(r['nodes'])
            assert np.isfinite(node).all() and abs(node[:,2]@node[:,3]-r['value'])/abs(r['value'])<5e-14
        result=np.asarray([r['value'] for r in native_rows]);assert np.isfinite(result).all() and np.all(result>0)
    time.sleep(2)
    return result,[request,output,receipt]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true')
    ap.add_argument('--worker-probe',type=int);ap.add_argument('--worker-rule',type=int)
    args=ap.parse_args();out=args.output.resolve()
    if args.worker_probe is not None:return pure_worker(out,args.worker_probe,args.worker_rule)
    prior,keys,nominal,rows,constants,records=inputs()
    review=BASE.parent/'review-nuclear-smith-moniz-total-ff-composition/result.json'
    assert review.exists()
    bridge=read(review)
    assert bridge['state']=='source_only_conditional_composition_review_passed' and not bridge['findings']
    assert set(bridge['controls'])==set(keys) and bridge['no_parameter_dependent_geometry']
    composition_files=verified_files(bridge['files'])
    p=dict(zip(keys,nominal[:len(keys)]))
    assert all(p[k]>0 for k in bridge['regular_neighborhood']['positive_BBA_denominator_coefficients'])
    assert p['QEL-Ma']>0 and p['AnomMagnMoment-P']!=0 and p['QEL-CC-XSecScale']>0 and p['CKM-Vud']!=0
    coordinates=keys+('kf_p','kf_n','binding','energy')
    representatives=('QEL-CC-XSecScale','BBA07-Gep-p4','QEL-Ma','AnomMagnMoment-P')
    direct=('kf_p','kf_n','binding','energy')+representatives
    records += [BASE/'native-refinement-v1/identity.json',BASE/'native-refinement-v1/summary.json',review,Path(__file__)]
    identity=dict(files={**prior['files'],**composition_files,**{str(p):sha(p) for p in records}},external=prior['external'],build=prior['build'],
                  binary=str(ROOT/'out/reference/nuclear_smith_moniz_total_refined'),coordinates=list(coordinates),nominal=nominal.tolist(),
                  orders=[[16,24,96],[24,32,96]],native_order=[2048,32],direct_native_coordinates=list(direct),steps=[1e-4,3e-5],
                  gradient_gate=3e-6,value_refinement_gate=3e-7,worker_timeout_seconds=300,
                  scope='C12 E8 both muon signs SuSA kF table/Er=.02; all46 refined partials; direct8 two-step native integralFD, remainingFF/model partials source-locked compositional evidence; no general total/tune/default numerical Integral claim')
    if out.exists():assert args.resume and read(out/'identity.json')==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    check_identity(identity);ident=sha(out/'identity.json')
    # Reuse only the exact same pure integrand, live inputs and paired rules.
    # New records bind verified arrays to the fresh processing identity and
    # explicitly retain original result/source hashes; no native receipt edits.
    original=BASE/'derivatives-v3';before=read(original/'identity.json')
    assert before['nominal']==identity['nominal'] and before['coordinates']==identity['coordinates']
    assert before['orders']==identity['orders'] and before['external']==identity['external']
    for p,h in before['files'].items():assert sha(p)==h
    migration=BASE/'derivative-native-continuation-v1/bridge.json'
    bridge=read(migration);assert bridge['original_processor_sha256']==sha(ROOT/'scripts/qualify_nuclear_smith_moniz_total.py')
    assert bridge['new_processor_sha256']==sha(Path(__file__))
    for probe in (14,-14):
        for rule in range(2):
            oldpath=original/f'pure-probe{probe}-rule{rule}.json';old=read(oldpath)
            assert old['identity']==sha(original/'identity.json')
            new={**old,'identity':ident,'processing_origin':{'result':str(oldpath),'result_sha256':sha(oldpath),'identity_sha256':sha(original/'identity.json'),'bridge_sha256':sha(migration)}}
            path=out/oldpath.name
            if path.exists():assert read(path)==new
            else:save(path,new)
    pure={}
    for rule in range(2):
        for probe in (14,-14):
            path=out/f'pure-probe{probe}-rule{rule}.json'
            if not path.exists():
                command=[sys.executable,str(Path(__file__)), '--output',str(out),'--worker-probe',str(probe),'--worker-rule',str(rule)]
                with (out/f'pure-probe{probe}-rule{rule}.log').open('w') as log:
                    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                    # Time waiting for the shared lock is not execution time.
                    # The child keeps health output; the external watchdog below
                    # limits only active worker wall time after lock acquisition.
                    while process.poll() is None:
                        print(f'All46 total partials probe{probe}/rule{rule}: queued or active; prior rules checkpointed',flush=True)
                        time.sleep(20)
                    if process.returncode:raise subprocess.CalledProcessError(process.returncode,command)
            record=read(path);assert record['identity']==ident;pure[(probe,rule)]=record
            time.sleep(2)
    scales=np.maximum(abs(nominal),.01)
    baseline=np.asarray([pure[(p,1)]['value'] for p in (14,-14)])
    jac=np.asarray([pure[(p,1)]['jacobian'] for p in (14,-14)])
    refinement=[]
    for probe in (14,-14):
        coarse,fine=pure[(probe,0)],pure[(probe,1)]
        value=abs(coarse['value']-fine['value'])/abs(fine['value'])
        errors=abs(np.asarray(coarse['jacobian'])-fine['jacobian'])*scales/abs(fine['value'])
        record=dict(probe=probe,value=value,maximum_gradient=float(np.max(errors)),per_coordinate=dict(zip(coordinates,errors.tolist())))
        refinement.append(record);save(out/'refinement.json',refinement)
        assert value<identity['value_refinement_gate'] and np.max(errors)<identity['gradient_gate'],record
    checks=[]
    for key in direct:
        index=coordinates.index(key);done=out/f'coordinate-{index:02d}.json'
        if done.exists():
            record=read(done);assert record['identity']==ident and all(sha(p)==h for p,h in record['files'].items())
            assert all(r['scaled_error']<identity['gradient_gate'] for r in record['checks']);checks.extend(record['checks']);continue
        records=[];files=[]
        for fraction in identity['steps']:
            h=fraction*scales[index];pair=[]
            for sign in (-1,1):
                x=nominal.copy();x[index]+=sign*h
                values,paths=native(out,identity,keys,rows,x,key,f'coordinate-{index:02d}-h{fraction:g}-s{sign}')
                pair.append(values);files.extend(paths)
            fd=(pair[1]-pair[0])/(2*h);errors=abs(fd-jac[:,index])*scales[index]/abs(baseline)
            record=dict(key=key,step=h,scaled_error=float(np.max(errors)),native_fd=fd.tolist(),analytic=jac[:,index].tolist())
            save(out/f'coordinate-{index:02d}-h{fraction:g}-comparison.json',record)
            assert np.max(errors)<identity['gradient_gate'],record
            records.append(record)
        result=dict(identity=ident,checks=records,files={str(p):sha(p) for p in files});save(done,result);checks.extend(records)
        save(out/'progress.json',dict(completed_direct_coordinates=len(checks)//2,required_direct_coordinates=len(direct),maximum_scaled_native_fd=max(r['scaled_error'] for r in checks)))
        print({'key':key,'completed_direct_coordinates':len(checks)//2,'maximum_scaled_native_fd':max(r['scaled_error'] for r in records)},flush=True)
    save(out/'summary.json',dict(passed=True,scope=identity['scope'],refined_coordinates=46,direct_native_coordinates=list(direct),
                                two_step_native_checks=len(checks),compositional_ff_model_coordinates=42,
                                maximum_native_fd=max(r['scaled_error'] for r in checks),
                                maximum_gradient_refinement=max(r['maximum_gradient'] for r in refinement),
                                maximum_value_refinement=max(r['value'] for r in refinement),native_default_integral_qualified=False))


if __name__=='__main__':main()
