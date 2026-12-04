#!/usr/bin/env python3
"""Replay bounded saved baseline MEC science, without new native computation."""
from pathlib import Path
import argparse,ast,fcntl,gzip,hashlib,json,os,subprocess,tempfile,threading,time
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/mec-general'
SAVED=BASE/'susa-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def result(p):return json.loads(gzip.decompress(Path(p).read_bytes()))
def save(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def verify_saved():
    qualification=read(BASE/'qualification.json');identity=read(SAVED/'identity.json')
    assert qualification['passed'] and identity['genie_commit']=='b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
    verified={str(BASE/'qualification.json'):sha(BASE/'qualification.json')}
    bridge={}
    for mapping in (qualification['artifacts'],qualification['science_source_hashes'],identity['files']):
        for p,h in mapping.items():
            path=Path(p) if Path(p).is_absolute() else ROOT/p
            current=sha(path)
            if current!=h and path==ROOT/'src/genie_diff_scanner/models/nuclear_general.py':
                commit='d995e5176d05202f845e48fcf38fd9298c96e22e'
                historical=subprocess.check_output(['git','-C',str(ROOT),'show',commit+':src/genie_diff_scanner/models/nuclear_general.py'])
                assert hashlib.sha256(historical).hexdigest()==h
                old,new=ast.parse(historical),ast.parse(path.read_text())
                names=('Target','load_fermi_table','table_fermi_momentum');nodes={}
                for name in names:
                    before=next(n for n in old.body if getattr(n,'name',None)==name)
                    after=next(n for n in new.body if getattr(n,'name',None)==name)
                    assert ast.dump(before,include_attributes=False)==ast.dump(after,include_attributes=False)
                    nodes[name]=hashlib.sha256(ast.dump(after,include_attributes=False).encode()).hexdigest()
                bridge=dict(path=str(path),historical_commit=commit,historical_sha256=h,current_sha256=current,identical_AST_dependencies=nodes,scope='Only MEC nuclear Target and Fermi-table helpers are consumed; unrelated histogram edits do not change them')
            else:assert current==h,('Saved science drift',p)
            verified[str(path)]=current
    native=[];images={}
    # Baseline and required-column/finite-bin calls have no optional algorithms.
    # Keep compressed original outputs canonical, rather than copying native payloads.
    for receipt in sorted((SAVED/'native').glob('*/receipt.json')):
        r=read(receipt);request=r['request']
        if any(row[2]=='alg' for row in request['overrides']):continue
        assert request['identity']==digest(identity)
        assert receipt.parent.name==digest(request)
        raw=receipt.parent/'native.jsonl.gz';assert sha(raw)==r['output_sha256']
        for name,h in r['files'].items():assert sha(SAVED/r['attempt']/name)==h
        for p,h in r['loaded_image_hashes'].items():
            assert p not in images or images[p]==h;images[p]=h
        verified[str(receipt)]=sha(receipt);verified[str(raw)]=sha(raw)
        native.append(dict(receipt=str(receipt),output=str(raw),request_sha256=digest(request)))
    for p,h in images.items():assert sha(p)==h;verified[p]=h
    assert len(native)>80
    return dict(passed=True,files=verified,source_bridge=bridge,native_cache=native,native_reruns=0,scope='Saved baseline/required XML/finite-bin calls only; optional W maps excluded')

def fixtures():
    baseline=read(SAVED/'baseline.json')['cases'];columns=read(SAVED/'required-xml-columns.json');projection=read(SAVED/'projections.json')
    rows=columns['points'];fixtures=[]
    for target,probe in ((1000060120,11),(1000180400,11),(1000180400,14)):
        case=next(c for c in baseline if c['native']['target']==target and c['native']['probe']==probe)
        n=case['native'];index=next(i for i,r in enumerate(rows) if r[:5]==[target,probe,n['energy'],n['kinetic'],n['cosine']])
        gradient={r['column']:r['ad'][index] for r in columns['records']}
        fixtures.append(make_fixture('point-'+str(target)+'-'+str(probe),case,[n['energy'],n['kinetic'],n['cosine']],case['standalone'],gradient,'d2Sigma_dTl_dcostheta'))
    for p in projection:
        case=next(c for c in baseline if c['native']['target']==1000180400 and c['native']['probe']==p['probe'])
        f=make_fixture('bin-1000180400-'+str(p['probe']),case,[case['native']['energy'],*p['bounds']],p['standalone'],{r['parameter']:r['ad'] for r in p['fd']},'guard_q0_q3_bin')
        f['saved_refinement_difference']=p['standalone_refinement_difference']
        # Explicit numerical absolute floor for roundoff-sized inactive columns.
        f['numerics']['absolute_tolerance']=abs(p['standalone'])*1e-12
        fixtures.append(f)
    return fixtures

def make_fixture(name,case,coordinates,value,gradient,observable):
    n=case['native'];em=n['probe']==11;target=n['target'];a,z=case['profile']['target'];parameters=case['parameters']
    asset=Path('/Users/pbarham/opt/genie-dev/data/evgen/hadron_tensors/crpa_susav2/SuSAv2_1000060120_MEC_EM.dat') if em else ROOT/'out/mec-general-assets/SuSAv2_1000060120_MEC_FullAll.dat'
    spec=dict(schema_version=1,algorithm='genie::SuSAv2MECPXSec',configuration='Default',reference_profile='saved baseline general SuSAv2 MEC; weak diagnostic only',parameters=parameters,selectors={'FermiMomentumTable':'SuSA','MECScaleAlg':None,'QvalueShifterAlg':None,'weak_asset_profile':'not_applicable' if em else 'explicit_one_subnormal_zeroed_diagnostic_not_nominal_G21'},assets=[dict(path=str(asset.resolve()),sha256=sha(asset),policy='strict',kind='MEC_EM' if em else 'MEC_FullAll')],constants=dict(incident_mass=n['incident_mass'],final_mass=n['final_mass'],alpha=1/137.03599976,fermi_constant=1.16639e-5),profile=dict(target_pdg=target,probe_pdg=n['probe'],kf_target_pdg=case['profile']['kf_target_pdg'],kf_reference_pdg=case['profile']['kf_reference_pdg'],reference_q_value=None))
    return dict(name=name,spec=spec,observable=observable,target=target,A=a,Z=z,probe=n['probe'],current='EM' if em else 'CC',points=[coordinates],expected=[value],jacobian=[[gradient[k] for k in sorted(parameters)]],numerics=dict(order=4,relative_tolerance=3e-6,absolute_tolerance=1e-30))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--only',nargs='*');ap.add_argument('--resume-from',type=Path);a=ap.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    stop=threading.Event();state={'unit':'verify saved provenance'}
    def pulse():
        while not stop.wait(20):print('Compiled MEC progress:',state['unit'],'; atomic unit checkpoints/resume active',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        evidence=verify_saved();save(out/'saved-evidence.json',evidence);print('Verified saved MEC sources/runtime/assets and',len(evidence['native_cache']),'native cache receipts; no native runs',flush=True)
        cases=fixtures();worker=ROOT/'scripts/check_compiled_mec_isolated.py'
        sources={str(p):sha(p) for p in [Path(__file__).resolve(),worker,ROOT/'src/genie_diff_scanner/core/mec.py',ROOT/'src/genie_diff_scanner/core/compiled.py',ROOT/'tests/test_compiled_mec.py']}
        for p in read(BASE/'qualification.json')['science_source_hashes']:sources[p]=sha(p)
        identity=dict(sources=sources,saved_evidence_sha256=sha(out/'saved-evidence.json'),fixture_names=[f['name'] for f in cases])
        ip=out/'identity.json'
        if ip.exists():assert read(ip)==identity,'Changed source revision requires a fresh versioned output'
        else:save(ip,identity)
        for f in cases:
            if a.only and f['name'] not in a.only:continue
            unit=out/f['name'];unit.mkdir(exist_ok=True);inp=unit/'fixture.json';res=unit/'result.json.gz';receipt=unit/'receipt.json'
            if inp.exists():assert read(inp)==f
            else:save(inp,f)
            if receipt.exists():
                r=read(receipt);assert r['identity_sha256']==sha(ip) and r['fixture_sha256']==sha(inp) and r['result_sha256']==sha(res) and result(res)['passed'];print('Resumed verified',f['name'],flush=True);continue
            if a.resume_from is not None:
                old=a.resume_from.resolve()/f['name'];previous=old/'receipt.json'
                if previous.exists() and read(old/'fixture.json')==f:
                    old_identity=read(a.resume_from.resolve()/'identity.json')
                    assert old_identity['saved_evidence_sha256']==identity['saved_evidence_sha256']
                    for path,h in old_identity['sources'].items():
                        if path!=str(Path(__file__).resolve()):assert sha(path)==h
                    prior=read(previous);payload=old/'result.json.gz'
                    assert prior['fixture_sha256']==sha(inp) and prior['result_sha256']==sha(payload)
                    r=result(payload);assert r['passed']
                    for path,h in r['production_source_hashes'].items():assert sha(path)==h
                    os.link(payload,res)
                    save(receipt,dict(prior,identity_sha256=sha(ip),reuse_from=str(previous),reuse_receipt_sha256=sha(previous)))
                    print('Reused matching completed scientific unit',f['name'],flush=True);continue
            state['unit']=f['name']+' waiting for shared heavy lock'
            with tempfile.TemporaryDirectory(prefix='compiled-mec-') as scratch:
                home=Path(scratch).resolve();environment=dict(HOME=str(home),PATH='/usr/bin:/bin',LANG='C.UTF-8',JAX_PLATFORMS='cpu')
                command=[str(ROOT/'.venv/bin/python'),'-I',str(worker),str(inp),str(res)]
                with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX);state['unit']=f['name']+' isolated value/fullJac/JVP/full-basis VJP';began=time.monotonic()
                    with (unit/'stdout.log').open('w') as log:completed=subprocess.run(command,cwd=home,env=environment,stdout=log,stderr=subprocess.STDOUT,timeout=900)
                    if completed.returncode:raise RuntimeError('Preserved failed unit '+str(unit/'stdout.log'))
                    r=result(res);assert r['passed'] and not r['reference_reads'] and not r['native_modules'] and not r['forbidden_attempts']
                    save(receipt,dict(passed=True,identity_sha256=sha(ip),fixture_sha256=sha(inp),result_sha256=sha(res),command=command,environment=environment,cwd=str(home),seconds=time.monotonic()-began))
                print('Checkpoint',f['name'],'passed in',round(time.monotonic()-began,2),'seconds',flush=True);time.sleep(2)
        names=[f['name'] for f in cases if (out/f['name']/'receipt.json').exists()]
        if len(names)==len(cases):
            results=[result(out/n/'result.json.gz') for n in names]
            save(out/'summary.json',dict(passed=True,profiles=len(results),point_profiles=3,bin_profiles=2,native_reruns=0,operators=['direct unwrapped batch values','compiled value','fullJac','matrix-free JVP','full-basis VJP'],max_value_scaled=max(r['value_scaled'] for r in results),max_direct_unwrapped_scaled=max(r['direct_unwrapped_scaled'] for r in results),max_jacobian_scaled=max(r['jacobian_scaled'] for r in results),max_jvp_scaled=max(r['jvp_scaled'] for r in results),max_vjp_scaled=max(r['vjp_scaled'] for r in results),scope='Saved baseline C12/Ar40 EM and Ar40 muon diagnostic only; no native-total/tune/nominal-weak claim',files={str(p):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='summary.json'}))
        print('Compiled MEC profiles completed:',len(names),'of',len(cases),flush=True)
    finally:stop.set()
if __name__=='__main__':main()
