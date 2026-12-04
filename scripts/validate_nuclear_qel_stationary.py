#!/usr/bin/env python3
"""Bounded stationary native-value pilot; all completed cases are reusable.

This first value/refinement pilot does not qualify integrated XML gradients.
The native observer uses the unchanged adaptive two-angle projection, whereas
the pure implementation reduces the measure to one stationary Q-squared rule.
"""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import nuclear_qel_stationary as s,nuclear_qel_com as q
from genie_diff_scanner.models import nuclear_general as n,free_weak as w
from validate_nuclear_histogram_quadrature import slot,save
ROOT=Path(__file__).resolve().parents[1];AUDIT=ROOT/'audit/full-port-execution-2026-10-31'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();out=args.output.resolve()
    prerequisites=AUDIT/'nuclear-qel-stationary/tests-v2/summary.json'
    assert prerequisites.exists() and json.loads(prerequisites.read_text())['passed']
    build_path=ROOT/'out/reference/nuclear-qel-stationary-build.json';build=json.loads(build_path.read_text())
    binary=ROOT/'out/reference/nuclear_qel_stationary';assert sha(binary)==build['binary_sha256']
    for path,digest in build['sources'].items():assert sha(ROOT/path)==digest
    prior=AUDIT/'nuclear-qel-local/qualification-v1/identity.json'
    runtime=json.loads(prior.read_text())
    for group in ('native_sources','xml','pdg'):
        for path,digest in runtime[group].items():assert sha(path)==digest
    sources=[Path(__file__),prerequisites,prior,build_path]
    sources += [ROOT/'src/genie_diff_scanner/models'/f'{name}.py' for name in ('nuclear_qel_stationary','nuclear_qel_com','free_weak','elastic_form_factors','nuclear_general')]
    rows=[]
    for probe in (12,-12,14,-14,16,-16):
        for energy in (.8,12.):
            for removal in (-.03,.0317):
                rows.append([probe,12,6,energy,0.,0.,0.,removal,0.,.23,.71,'UseNuclearModel'])
    for mode in ('OnShell','UseGroundStateRemnant','ValenciaStyleQValue'):
        for probe in (14,-14):rows.append([probe,12,6,.8,0.,0.,0.,.0317,0.,.23,.71,mode])
    identity={'files':{str(path):sha(path) for path in sources},'build':build,'rows':rows,'orders':[32,64],
              'gates':{'native_relative':3e-8,'rule_refinement_relative':1e-7},
              'scope':'C12 stationary state values for six signs/flavors and four binding modes; no state average or XML-gradient acceptance'}
    if out.exists():assert args.resume and json.loads((out/'identity.json').read_text())==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    request=out/'native.txt';output=out/'native.jsonl';receipt_path=out/'native.receipt.json'
    content=''.join(' '.join(format(x,'.17g') if isinstance(x,float) else str(x) for x in row)+'\n' for row in rows)
    if request.exists():assert request.read_text()==content
    else:request.write_text(content)
    command=[str(binary),str(request),str(output),'1','1e-10']
    with slot('Native stationary adaptive values '+str(len(rows))+' states'):
        if receipt_path.exists():
            receipt=json.loads(receipt_path.read_text())
            assert receipt['command']==command and receipt['request_sha256']==sha(request) and receipt['output_sha256']==sha(output)
            assert all(sha(path)==digest for path,digest in receipt['images'].items())
        else:
            assert not output.exists(),'Preserve unreceipted native output'
            start=time.monotonic()
            with (out/'native.log').open('w') as log:
                result=subprocess.run(command,env=dict(os.environ,GENIE='/Users/pbarham/opt/genie-dev'),stdout=log,stderr=subprocess.STDOUT)
            assert result.returncode==0,'Inspect preserved native log/output'
            native=[json.loads(line) for line in output.read_text().splitlines()]
            save(receipt_path,{'command':command,'request_sha256':sha(request),'output_sha256':sha(output),
                 'seconds':time.monotonic()-start,'images':{p:sha(p) for p in native[0]['loaded_images'] if Path(p).is_file()}})
    time.sleep(2)
    native=[json.loads(line) for line in output.read_text().splitlines()];meta=native[0];assert len(native)==len(rows)+1
    parameters={key:float(value['value']) for group in ('elastic_registry','axial_registry','registry') for key,value in meta[group].items() if key in w.cc_parameter_keys()}
    assert len(parameters)==42
    options={'gf':meta['gf'],'pion_mass':meta['pion_mass'],'q2_min':meta['q2_min']}
    compiled={};progress=[]
    for index,(request_row,row) in enumerate(zip(rows,native[1:])):
        assert row['probe']==request_row[0] and row['energy']==request_row[3] and row['removal_input']==request_row[7]
        assert row['momentum']==[0.,0.,0.] and row['integration_failures']==0
        path=out/f'case-{index}.json'
        if path.exists():progress.append(json.loads(path.read_text()));continue
        state=s.State(*(row[key] for key in ('removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')))
        spec=q.Spec(n.Target(row['a'],row['z'],row['probe']>0),row['probe'],row['binding_mode'])
        with slot(f'Pure stationary case {index+1}/{len(rows)}'):
            assert all(sha(path)==digest for path,digest in identity['files'].items())
            values=[];statuses=[]
            for order in identity['orders']:
                key=(spec,order)
                if key not in compiled:
                    compiled[key]=jax.jit(lambda state,energy,spec=spec,order=order:s.integral(parameters,state,spec,energy,order=order,**options))
                result=compiled[key](state,row['energy']);jax.block_until_ready(result)
                values.append(float(result.total));statuses.append([int(result.value_status[0]),int(result.gradient_status[0])])
            scale=max(abs(row['value']),1e-28)
            record={'index':index,'request':request_row,'native':row['value'],'pure':values,'statuses':statuses,
                    'native_relative_error':abs(values[-1]-row['value'])/scale,
                    'rule_relative_change':abs(values[-1]-values[0])/scale,'native_calls':row['native_calls']}
            save(path,record);progress.append(record);save(out/'progress.json',progress);print(record,flush=True)
            assert np.isfinite(values).all() and record['native_relative_error']<identity['gates']['native_relative']
            assert record['rule_relative_change']<identity['gates']['rule_refinement_relative']
        time.sleep(2)
    # Recheck saved case acceptance as well as newly evaluated cases.
    assert all(row['native_relative_error']<3e-8 and row['rule_relative_change']<1e-7 for row in progress)
    save(out/'summary.json',{'passed':True,'scope':identity['scope'],'native_state_cases':len(rows),
         'maximum_native_relative_error':max(row['native_relative_error'] for row in progress),
         'maximum_rule_relative_change':max(row['rule_relative_change'] for row in progress),
         'gradient_acceptance':False,'full_nuclear_QE_acceptance':False,'results':progress})


if __name__=='__main__':main()
