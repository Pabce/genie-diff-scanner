#!/usr/bin/env python3
"""Native XML/radius partials of the defined bound-nucleus averaged tensor."""
import argparse, hashlib, json, os, subprocess, time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_averaged as model, nuclear_nieves_fermi as fermi, free_weak as weak
from genie_diff_scanner.models.nuclear_general import Target
from validate_nuclear_histogram_quadrature import slot, save
from validate_nuclear_smith_moniz import verify_xml_namespace

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-nieves-averaged'
GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
    pilot=BASE/'pilot-v1';assert read(pilot/'summary.json')['passed'];prior=read(pilot/'identity.json')
    assert all(sha(p)==h for p,h in prior['files'].items()) and all(sha(p)==h for p,h in prior['external'].items());verify_xml_namespace(GENIE/'config',prior['external'])
    build_path=ROOT/'out/reference/nuclear-nieves-averaged-xml-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_nieves_averaged_xml'
    assert sha(binary)==build['binary_sha256'] and all(sha(p)==h for p,h in build['sources'].items())
    path=pilot/'BR-SuSA-RPA1/native.jsonl';meta,*baseline_rows=map(json.loads,path.read_text().splitlines())
    ffkeys=tuple(k for k in weak.cc_parameter_keys() if k not in ('CabibboAngle','QEL-CC-XSecScale'));assert len(ffkeys)==40
    baseline={k:float(v['value']) for group in ('registry','elastic_registry','axial_registry') for k,v in meta[group].items() if k in weak.cc_parameter_keys()}
    assert set(baseline)==set(weak.cc_parameter_keys())
    table={int(k):value for k,value in meta['table_entries'].items()}
    selected=sorted({(row['selected_table_key'],species) for row in baseline_rows for species in ('p','n')})
    assert len(selected)==4
    keys=ffkeys+tuple(f'KF@{ion}:{species}' for ion,species in selected)+('radius',)
    x=np.asarray([baseline[k] for k in ffkeys]+[table[ion][species=='n'] for ion,species in selected]+[1.3]);scales=np.maximum(abs(x),.01)
    cases=prior['cases'];assert len(cases)==16 and len(keys)==45
    files={**prior['files'],str(Path(__file__)):sha(__file__),str(path):sha(path),str(pilot/'summary.json'):sha(pilot/'summary.json'),str(build_path):sha(build_path)}
    bridge=BASE/'xml-source-v1/source-bridge.json';files[str(bridge)]=sha(bridge)
    identity=dict(files=files,external=prior['external'],build=build,keys=keys,vector=x.tolist(),scales=scales.tolist(),cases=cases,baseline=baseline,table=table,selected=selected,steps=[1e-4,3e-5],value_gate=3e-10,gradient_gate=3e-6,scope='Bound-nucleus PrintDebugData=true averaged tensor: BR/SuSA/RPA-on, C12/Ar40 both signs and four synthetic transfers;40 FF XML plus four selected table cells and radius. CabibboAngle/CC scale are inactive for this helper. No physical density, free/OnShell, state average or total promotion.')
    identity=json.loads(json.dumps(identity))
    if out.exists():assert args.resume and read(out/'identity.json')==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    ident=sha(out/'identity.json')

    def evaluate(v):
        pars=dict(baseline);pars.update({k:v[i] for i,k in enumerate(ffkeys)})
        tab={k:jnp.asarray(value) for k,value in table.items()}
        for i,(ion,species) in enumerate(selected):tab[ion]=tab[ion].at[int(species=='n')].set(v[len(ffkeys)+i])
        values=[]
        for row,case in zip(baseline_rows,cases):
            a,z,sign,_,q,dq,m,*vectors=case;target=Target(a,z,sign>0)
            pol=fermi.polarization(target,v[-1],q,dq,m,local_branch=False,hbarc=meta['hbarc'],pion_mass=meta['pion_mass'],is_neutrino=sign>0,table=tab)
            ff=weak.ls_cc_form_factors(pars,dq*dq-q*q,row['initial_ff_mass'],pion_mass=meta['pion_mass'])
            result=model.contraction(jnp.asarray(vectors[:4]),jnp.asarray(vectors[4:]),q,dq,m,ff,pol.t0,pol.r00,probe_sign=sign,polarization=pol.coefficients)
            values.append(jnp.where(result.valid&pol.valid,jnp.where(pol.imaginary>meta['native_small'],0.,result.value),jnp.nan))
        return jnp.stack(values)

    pure_path=out/'pure.npz';pure_meta=pure_path.with_suffix('.json')
    with slot('Nieves averaged tensor 45-coordinate AD'):
        assert all(sha(p)==h for p,h in files.items())
        if pure_meta.exists():assert read(pure_meta)['identity']==ident and read(pure_meta)['sha256']==sha(pure_path)
        else:
            start=time.monotonic();value=np.asarray(jax.jit(evaluate)(jnp.asarray(x)));jac=np.asarray(jax.jit(jax.jacfwd(evaluate))(jnp.asarray(x)))
            assert np.isfinite(value).all() and np.isfinite(jac).all();np.savez_compressed(pure_path,value=value,jacobian=jac,vector=x,scales=scales)
            save(pure_meta,dict(identity=ident,sha256=sha(pure_path),seconds=time.monotonic()-start))
    time.sleep(2);pure=np.load(pure_path);value=pure['value'];jac=pure['jacobian']

    def native(v,label):
        folder=out/label;folder.mkdir(exist_ok=True);request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'receipt.json'
        changed=[row[:3]+[float(v[-1])]+row[4:] for row in cases];content=''.join(' '.join(map(str,row))+'\n' for row in changed)
        if request.exists():assert request.read_text()==content
        else:request.write_text(content)
        command=[str(binary),str(request),str(output),'BR','SuSA','1']+[f'{key}={float(v[i])}' for i,key in enumerate(keys[:-1])]
        if receipt.exists():
            rec=read(receipt);assert rec['command']==command and sha(request)==rec['request_sha256'] and sha(output)==rec['output_sha256'] and all(sha(p)==h for p,h in rec['images'].items())
        else:
            assert not output.exists();start=time.monotonic()
            with (folder/'native.log').open('w') as log:r=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,timeout=120)
            r.check_returncode();header=json.loads(output.read_text().splitlines()[0]);save(receipt,dict(command=command,request_sha256=sha(request),output_sha256=sha(output),seconds=time.monotonic()-start,images={p:sha(p) for p in header['loaded_images'] if Path(p).is_file()}))
        header,*rows=map(json.loads,output.read_text().splitlines());assert len(rows)==len(cases)
        assert header['provider']=='genie::FGMBodekRitchie' and header['provider_config']=='Default' and not header['lfg_empty_target'] and header['table_name']=='SuSA' and header['table_active']
        assert header['print_debug_data'] and not header['assume_free'] and header['rpa'] and header['registry']['PrintDebugData']['value'] and header['registry']['RPA']['value']
        assert header['registry']['FormFactorsAlg']==meta['registry']['FormFactorsAlg'] and header['ff_registry']['ElasticFormFactorsModel']==meta['ff_registry']['ElasticFormFactorsModel'] and header['ff_registry']['AxialFormFactorModel']==meta['ff_registry']['AxialFormFactorModel']
        resolved={k:float(item['value']) for group in ('registry','elastic_registry','axial_registry') for k,item in header[group].items() if k in ffkeys}
        assert resolved==dict(zip(ffkeys,map(float,v[:len(ffkeys)])))
        expected_table={k:list(vals) for k,vals in table.items()}
        for i,(ion,species) in enumerate(selected):expected_table[ion][species=='n']=float(v[len(ffkeys)+i])
        assert {int(k):vals for k,vals in header['table_entries'].items()}==expected_table
        for row,base,case in zip(rows,baseline_rows,changed):
            assert [row[k] for k in ('a','z','sign','radius','q0','momentum','mass')]+row['neutrino']+row['lepton']==case
            assert row['selected_table_key']==base['selected_table_key']
            assert row['kf_initial']==expected_table[row['selected_table_key']][row['sign']>0]
            assert row['kf_final']==expected_table[row['selected_table_key']][row['sign']<0]
            assert (row['imaginary']>header['native_small'])==(base['imaginary']>meta['native_small'])
        return np.asarray([row['value'] for row in rows]),[request,output,receipt]

    with slot('Nieves averaged tensor XML nominal native'):
        nominal,paths=native(x,'nominal')
    time.sleep(2);denom=np.maximum(abs(nominal),1e-12);err=float(np.max(abs(value-nominal)/denom));save(out/'nominal-comparison.json',dict(maximum_scaled=err,files={str(p):sha(p) for p in paths}));assert err<identity['value_gate']
    checks=[]
    for i,key in enumerate(keys):
        done=out/f'coordinate-{i:02d}.json'
        if done.exists():
            record=read(done);assert record['identity']==ident and all(sha(p)==h for p,h in record['files'].items()) and all(c['scaled_error']<identity['gradient_gate'] for c in record['checks']);checks.extend(record['checks']);continue
        with slot(f'Nieves averaged tensor XML {i+1}/{len(keys)} {key}'):
            assert all(sha(p)==h for p,h in files.items());results=[];paths=[]
            for fraction in identity['steps']:
                step=fraction*scales[i];pair=[]
                for sign in (-1,1):
                    v=x.copy();v[i]+=sign*step;vals,pp=native(v,f'coordinate-{i:02d}-h{fraction:g}-s{sign}');pair.append(vals);paths.extend(pp)
                fd=(pair[1]-pair[0])/(2*step);scaled=float(np.max(abs(fd-jac[:,i])*scales[i]/denom))
                rec=dict(key=key,step=step,scaled_error=scaled,native_fd=fd.tolist(),analytic=jac[:,i].tolist());save(out/f'coordinate-{i:02d}-h{fraction:g}.json',rec);assert scaled<identity['gradient_gate'],rec;results.append(rec)
            save(done,dict(identity=ident,checks=results,files={str(p):sha(p) for p in paths}));checks.extend(results)
            save(out/'progress.json',dict(completed=i+1,required=len(keys)));print('Averaged tensor two native steps passed',i+1,len(keys),key,max(c['scaled_error'] for c in results),flush=True)
        time.sleep(2)
    save(out/'summary.json',dict(passed=True,scope=identity['scope'],points=len(cases),FF_XML=40,selected_table_XML=4,state_coordinates=['radius'],two_step_checks=len(checks),maximum_value_scaled=err,maximum_native_fd=max(c['scaled_error'] for c in checks),cross_section_or_integral_qualified=False))


if __name__=='__main__':main()
