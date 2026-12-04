#!/usr/bin/env python3
"""Bounded LO HEDIS mass/threshold/flavor/target value matrix; gradients separate."""
import argparse,fcntl,json,os,sys,threading,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.assets import lhagrid
from genie_diff_scanner.models import hedis_lo as he,hedis_lo_xsec as xs
from genie_diff_scanner.core import Target
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
BASE=ROOT/'audit/full-port-execution-2026-10-31/hedis/native-continuous-Rho003-v1'


def main(lock):
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    acq=json.loads((ROOT/'audit/full-port-execution-2026-10-31/hedis/source-plan-v1/cteq6-acquisition.json').read_text());member=next(f for f in acq['files'] if f['path'].endswith('.dat'))
    for f in acq['files']:assert sha(f['path'])==f['sha256']
    os.environ['LHAPDF_DATA_PATH']=str(Path(member['path']).parent.parent)+':/opt/homebrew/share/LHAPDF'
    grid=lhagrid.prepare(lhagrid.load(member['path'],expected_sha256=member['sha256'],force_positive=1,interpolator='logcubic'))
    prior=json.loads((BASE/'identity.json').read_text());sources=[Path(f) for f in prior['files']]+[Path(__file__)]
    for f,h in prior['files'].items():assert sha(f)==h
    native=DirectCampaign(out/'native',ROOT/'out/reference/hedis_continuous',sources,genie=GENIE,tune='GHE19_00c_00_000',timeout=180,
        native_profile='continuous_fullprecision_LO16x16;MassTerms0or1;QuarkThreshold0or1or2;all6signedflavors;C12species_or_assumeFree;fresh_process')
    channels=[];rows=[];sizes=[]
    kinematics=((5.,.3,1.),(20.,.2,4.),(1e4,.1,200.),(1e4,.001,3.),(3.,.3,.5))
    for probe in (12,-12,14,-14,16,-16):
        for hit in (2212,2112):
            for current in ('CC','NC'):
                choices=he.channels(current,probe,hit);selected=choices[:3] if current=='CC' else (choices[0],choices[1],choices[6])
                for c in selected:
                    channels.append(c);start=len(rows)
                    for assume in (0,1):
                        for e,x,q in kinematics:rows.append([1000060120,hit,probe,1 if current=='CC' else 2,e,x,q,c.initial,int(c.sea),c.final,assume])
                    sizes.append((start,len(rows)))
    channels=tuple(channels);assert len(channels)==72 and len(rows)==720
    closure={str(Path(m.__file__).resolve()):sha(m.__file__) for name,m in sys.modules.items() if name.startswith('genie_diff_scanner') and getattr(m,'__file__',None) and m.__file__.endswith('.py')}
    closure[str(Path(__file__).resolve())]=sha(__file__);identity=dict(sources=closure,native_identity=native.identity_hash,rows=rows,value_gate=5e-11)
    ip=out/'processing-identity.json'
    if ip.exists():assert digest(json.loads(ip.read_text()))==digest(identity)
    atomic_json(ip,identity);results=[]
    for threshold in (0,1,2):
        build=jax.jit(lambda p:he.structure_tables(p,grid,channels,serialization='continuous',threshold=threshold))
        for mass_terms in (False,True):
            tag=f'threshold{threshold}-mass{int(mass_terms)}';checkpoint=out/(tag+'.json')
            if checkpoint.exists():
                saved=json.loads(checkpoint.read_text());assert saved['processing_identity']==digest(identity);results.append(saved)
            else:
                overrides={'Rho':.03,'Quark-Threshold':threshold,'Mass-Terms':'True' if mass_terms else 'False'}
                raw=native('HEDIS',rows,overrides);header=raw[0];p={k:float(header['registry'][k]['value']) for k in xs.KEYS}
                tables=build({k:p[k] for k in he.KEYS});assert tables.defined
                predictions=[]
                for i,c in enumerate(channels):
                    lo,hi=sizes[i];point=np.array(rows[lo:hi]);ml=raw[1+lo]['lepton_mass']
                    for assume in (0,1):
                        part=point[assume*5:(assume+1)*5]
                        fn=jax.jit(lambda e,x,q:xs.from_tables(p,tables,c,e,x,q,target=Target(1000060120,12,6),channel_index=i,lepton_mass=ml,mass_terms=mass_terms,assume_free_nucleon=bool(assume),fermi_constant=header['gf']))
                        predictions.extend(np.asarray(fn(part[:,4],part[:,5],part[:,6])).tolist())
                expected=np.array([r['value_xq2'] for r in raw[1:]]);actual=np.array(predictions)
                np.testing.assert_allclose(actual,expected,rtol=identity['value_gate'],atol=1e-30);assert np.array_equal(actual==0,expected==0)
                values=out/(tag+'.npz');np.savez_compressed(values,native=expected,pure=actual)
                table_files={str(f):sha(f) for f in sorted(Path(header['table_directory']).glob('*')) if f.is_file()};assert len(table_files)==121
                saved=dict(passed=True,processing_identity=digest(identity),threshold=threshold,mass_terms=mass_terms,points=len(rows),positive=int(np.count_nonzero(expected)),max_relative=float(np.max(abs(actual-expected)/np.maximum(abs(expected),1e-30))),arrays_sha256=sha(values),table_files=table_files)
                atomic_json(checkpoint,saved);results.append(saved);print('HEDIS domain passed',tag,saved['positive'],saved['max_relative'],flush=True)
            fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(2);fcntl.flock(lock,fcntl.LOCK_EX);assert closure=={p:sha(p) for p in closure}
    atomic_json(out/'summary.json',dict(passed=True,profiles=results,points=sum(r['points'] for r in results),scope='Value-only stationary LO mass/threshold/flavor/C12 species and assume-free matrix. No broader derivative, integral, threshold3, default400-grid, NLO or tune claim.',sources=closure))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(15):print('HEDIS domain waiting/running; each native/configuration result checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('HEDIS domain waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main(lock)
    finally:stop.set()
