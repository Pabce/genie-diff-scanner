#!/usr/bin/env python3
"""Fresh continuous-observer HEDIS LO XML density checks, with exact checkpoints."""
import argparse,fcntl,gzip,json,os,sys,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets import lhagrid
from genie_diff_scanner.models import hedis_lo as he,hedis_lo_xsec as xs
from genie_diff_scanner.core import Target
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
BASE=ROOT/'audit/full-port-execution-2026-10-31/hedis/native-continuous-Rho003-v1'


def main(lock):
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--columns',nargs='*',default=[]);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    base=json.loads((BASE/'summary.json').read_text());header=base['header'];rows=base['rows']
    assert 'observer_full_precision_SF_serialization' in header['adapter_profile']
    baseline_receipts=list((BASE/'cache').glob('*.json'));assert len(baseline_receipts)==1
    baseline_receipt=json.loads(baseline_receipts[0].read_text());baseline_archive=baseline_receipts[0].with_suffix('.json.gz')
    assert sha(baseline_archive)==baseline_receipt['output_sha256']
    baseline_payload=json.loads(gzip.decompress(baseline_archive.read_bytes()));assert len(baseline_payload)==361
    acquisition=json.loads((ROOT/'audit/full-port-execution-2026-10-31/hedis/source-plan-v1/cteq6-acquisition.json').read_text())
    for f in acquisition['files']:assert sha(f['path'])==f['sha256']
    member=next(f for f in acquisition['files'] if f['path'].endswith('.dat'))
    os.environ['LHAPDF_DATA_PATH']=str(Path(member['path']).parent.parent)+':/opt/homebrew/share/LHAPDF'
    grid=lhagrid.prepare(lhagrid.load(member['path'],expected_sha256=member['sha256'],force_positive=1,interpolator='logcubic'))
    native_identity=json.loads((BASE/'identity.json').read_text())
    for f,h in native_identity['files'].items():assert sha(f)==h,f
    sources=[Path(f) for f in native_identity['files']]+[Path(__file__)]
    native=DirectCampaign(out/'native',ROOT/'out/reference/hedis_continuous',sources,genie=GENIE,tune='GHE19_00c_00_000',timeout=180,
        native_profile='full_precision_num_put_double_observer;fresh16x16_LO_cteq6_member0;Rho003;stationary_deuterium;all120quark_channels;no_events')
    channels=tuple(c for probe in (12,-12) for hit in (2212,2112) for current in ('CC','NC') for c in he.channels(current,probe,hit))
    keys=xs.KEYS;parameters={k:float(header['registry'][k]['value']) for k in keys};vector=jnp.array([parameters[k] for k in keys])
    mass_terms=str(header['registry']['Mass-Terms']['value']).lower() in ('true','1')
    x=jnp.array([.001,.1,.6]);q2=jnp.array([3.,200.,3000.])
    groups=[];start=0
    for probe in (12,-12):
        for hit in (2212,2112):
            for current in ('CC','NC'):
                n=len(he.channels(current,probe,hit));groups.append((start,start+n));start+=n
    # Each group has identical contraction/propagator/support; only its table
    # differs. vmap executes the real from_tables kernel per channel table.
    def evaluate(v):
        p=dict(zip(keys,v));tables=he.structure_tables({k:p[k] for k in he.KEYS},grid,channels,serialization='continuous')
        values=[]
        for lo,hi in groups:
            c=channels[lo]
            opts=dict(target=Target(1000010020,2,1),lepton_mass=baseline_payload[1+3*lo]['lepton_mass'],mass_terms=mass_terms,fermi_constant=header['gf'])
            def one(table):return xs.from_tables(p,he.Tables(tables.x,tables.q2,table[None,...],tables.defined),c,1e4,x,q2,**opts)
            values.append(jax.vmap(one)(tables.values[lo:hi]))
        return jnp.concatenate(values).reshape(-1)
    evaluate=jax.jit(evaluate);jacobian=jax.jit(jax.jacfwd(evaluate))
    closure={str(Path(m.__file__).resolve()):sha(m.__file__) for name,m in sys.modules.items() if name.startswith('genie_diff_scanner') and getattr(m,'__file__',None) and m.__file__.endswith('.py')}
    closure[str(Path(__file__).resolve())]=sha(__file__)
    identity=dict(sources=closure,native_identity=native.identity_hash,baseline_summary_sha256=sha(BASE/'summary.json'),baseline_receipt_sha256=sha(baseline_receipts[0]),parameters=parameters,keys=keys,
        density_value_gate=5e-11,fd_scaled_gate=3e-6,coordinate_scales={k:(abs(parameters[k]) if k=='XGrid-Min' else max(abs(parameters[k]),.1)) for k in keys},steps=[5e-5,1.25e-5],profile='continuous, Rho=.03, threshold0, 16x16')
    ip=out/'processing-identity.json'
    if ip.exists():assert digest(json.loads(ip.read_text()))==digest(identity)
    atomic_json(ip,identity);ih=digest(identity)
    def native_values(p,label):
        override={k:float(v) for k,v in p.items()};request=dict(identity=native.identity_hash,model='HEDIS',rows=rows,overrides=override);key=digest(request)
        receipt=native.cache/(key+'.json');fresh=None
        if not receipt.exists():
            attempt=key+f'-attempt-{len(list(native.cache.glob(key+"-attempt-*")))+1:03d}'
            cache_dir=ROOT/'out/hedis-cache'/attempt
            assert not cache_dir.exists(),('observer requires fresh table directory',cache_dir)
            fresh={'new_table_directory':str(cache_dir),'absent_before_native_call':True}
        raw=native('HEDIS',rows,override);h=raw[0]
        assert 'observer_full_precision_SF_serialization' in h['adapter_profile']
        table_dir=Path(h['table_directory']);assert table_dir.is_relative_to(ROOT/'out/hedis-cache')
        if fresh:assert table_dir.parent==Path(fresh['new_table_directory'])
        record=out/(label+'-tables.json');files={str(f):sha(f) for f in sorted(table_dir.glob('*')) if f.is_file()};assert len(files)==121
        if record.exists():assert json.loads(record.read_text())['files']==files
        else:atomic_json(record,dict(files=files,fresh=fresh,native_request=key))
        assert all(float(h['registry'][k]['value'])==p[k] for k in keys)
        return np.array([r['value_xq2'] for r in raw[1:]])
    nom=out/'nominal.npz'
    if nom.exists():
        info=json.loads((out/'nominal.json').read_text());assert info['identity']==ih and info['sha256']==sha(nom)
        saved=np.load(nom);value=saved['value'];jac=saved['jacobian'];expected=saved['native']
    else:
        print('HEDIS continuous all17 XML Jacobian compilation',flush=True)
        value=np.asarray(evaluate(vector));jac=np.asarray(jacobian(vector));expected=native_values(parameters,'nominal')
        np.testing.assert_allclose(value,expected,rtol=identity['density_value_gate'],atol=1e-30)
        assert np.all(np.isfinite(jac))
        np.savez_compressed(nom,value=value,jacobian=jac,native=expected)
        atomic_json(out/'nominal.json',dict(identity=ih,sha256=sha(nom),max_relative=float(np.max(abs(value-expected)/np.maximum(abs(expected),1e-30)))))
    # Each zero channel is retained; floor relative to the maximum channel at
    # this point avoids certifying derivatives merely from a large total sum.
    scale=np.maximum(abs(expected).reshape(120,3),1e-10*np.max(abs(expected).reshape(120,3),axis=0)).reshape(-1)
    selected=set(args.columns);assert selected<=set(keys);checks=[]
    for column,key in enumerate(keys):
        if selected and key not in selected:continue
        for fraction in identity['steps']:
            step=fraction*identity['coordinate_scales'][key];pair=[]
            for sign in (-1,1):
                p={**parameters,key:parameters[key]+sign*step};label=f'fd-{key}-{fraction}-{sign}'
                checkpoint=out/(label+'.json')
                if checkpoint.exists():
                    saved=json.loads(checkpoint.read_text());assert saved['identity']==ih and saved['parameters']==p
                    nv=np.array(saved['native'])
                else:
                    nv=native_values(p,label);actual=np.asarray(evaluate(jnp.array([p[k] for k in keys])))
                    np.testing.assert_allclose(actual,nv,rtol=identity['density_value_gate'],atol=1e-30)
                    atomic_json(checkpoint,dict(identity=ih,parameters=p,native=nv.tolist(),pure=actual.tolist()))
                pair.append(nv)
            fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,column])*identity['coordinate_scales'][key]/scale))
            check=dict(key=key,step=step,max_scaled=error,zero_ad_outputs=int(np.count_nonzero(jac[:,column]==0)))
            checks.append(check);atomic_json(out/'progress.json',checks);assert error<identity['fd_scaled_gate'],check
        print('HEDIS continuous XML passed '+key,flush=True)
        fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2);fcntl.flock(lock,fcntl.LOCK_EX)
        assert closure=={p:sha(p) for p in closure}
    atomic_json(out/'summary.json',dict(passed=True,identity=ih,coordinates=len(checks)//2,checks=checks,maximum_scaled_fd=max(c['max_scaled'] for c in checks),
        native_calls=native.calls,cached=native.cached,scope='Recorded stationary continuous Rho=.03 threshold0 16x16 cteq6 density profile; no quantized-gradient, integral, default400grid, NLO or tune promotion',sources=closure))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(15):print('HEDIS XML waiting/running; completed native vectors and derivative coordinates checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('HEDIS XML waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main(lock)
    finally:stop.set()
