#!/usr/bin/env python3
"""Independent retained-removal expected-value pilot, with immutable checkpoints.

The native observer integrates its exact TH1 latent measure and linked native
stationary angular density. It does not relabel one random Integral call as an
expectation, and this pilot does not qualify integrated XML derivatives.
"""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import nuclear_qel_high_energy as h,nuclear_qel_stationary as s
from genie_diff_scanner.models import nuclear_qel_local as l,nuclear_qel_com as q
from genie_diff_scanner.models import nuclear_general as n,nuclear_histogram_quadrature as hist,free_weak as w
from validate_nuclear_histogram_quadrature import slot,save
ROOT=Path(__file__).resolve().parents[1];AUDIT=ROOT/'audit/full-port-execution-2026-10-31'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse_native(output):
    rows=[json.loads(line) for line in output.read_text().splitlines()]
    meta,profile=rows[:2];partial=rows[2:-1];total=rows[-1]
    assert profile['physical_momentum']==[0,0,0] and profile['radius']==0
    assert total['complete_momentum_average'] and total['failures']==0
    assert len(partial)==profile['momentum_nodes']
    assert all(row['physical_momentum']==[0,0,0] and row['failures']==0 for row in partial)
    assert all(a==b for _,a,b in profile['public_prob_checks'])
    return meta,profile,partial,total


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();out=args.output.resolve()
    prerequisite=AUDIT/'nuclear-qel-stationary/seal.json';assert json.loads(prerequisite.read_text())['passed']
    build_path=ROOT/'out/reference/nuclear-qel-high-energy-build.json';build=json.loads(build_path.read_text())
    binary=ROOT/'out/reference/nuclear_qel_high_energy';assert sha(binary)==build['binary_sha256']
    for path,digest in build['sources'].items():assert sha(ROOT/path)==digest
    prior=AUDIT/'nuclear-qel-local/qualification-v1/identity.json';runtime=json.loads(prior.read_text())
    for group in ('native_sources','xml','pdg'):
        for path,digest in runtime[group].items():assert sha(path)==digest
    paths=[Path(__file__),prerequisite,build_path,prior,ROOT/'uv.lock']
    paths += [ROOT/'src/genie_diff_scanner/models'/f'{name}.py' for name in ('nuclear_qel_high_energy','nuclear_qel_stationary','nuclear_qel_local','nuclear_qel_com','nuclear_qel_angles','nuclear_histogram_quadrature','nuclear_general','nuclear_radial','free_weak','elastic_form_factors')]
    cases=[{'probe':probe,'energy':12.,'pmax':1.0005,'cutoff':.70037,'src':.2,'removal':.0317,'momdep':momdep,'positive':True,'binding':'UseNuclearModel'} for probe in (14,-14) for momdep in (False,True)]
    orders=[(8,64,16),(16,128,32)]
    identity={'files':{str(p):sha(p) for p in paths},'jax_version':jax.__version__,'numpy_version':np.__version__,'build':build,'cases':cases,'native_orders':orders,'pure_orders':[[8,32],[16,64],[32,128]],
      'gates':{'native_value_relative':3e-8,'value_refinement_relative':1e-7,'measure_absolute':3e-12},
      'scope':'C12 nu_mu/antinu_mu E12 latent retained-removal expectation; constant and correlated positive-removal non-MB profiles; value/refinement pilot only'}
    # JSON's tuple conversion must also match resumed on-disk identity.
    identity=json.loads(json.dumps(identity))
    if out.exists():assert args.resume and json.loads((out/'identity.json').read_text())==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    progress=[]
    for index,case in enumerate(cases):
        dest=out/f'case-{index}';dest.mkdir(exist_ok=True)
        saved=dest/'summary.json'
        if saved.exists():
            record=json.loads(saved.read_text());assert all(sha(p)==v for p,v in record['files'].items())
            for receipt in dest.glob('*.receipt.json'):
                assert all(sha(p)==v for p,v in json.loads(receipt.read_text())['images'].items())
            progress.append(record);continue
        native_results=[]
        for po,qo,phio in orders:
            label=f'p{po}-q{qo}-phi{phio}';request=dest/f'{label}.txt';output=dest/f'{label}.jsonl';receipt_path=dest/f'{label}.receipt.json'
            row=[case['probe'],12,6,case['energy'],case['pmax'],case['cutoff'],case['src'],case['removal'],int(case['momdep']),int(case['positive']),case['binding'],po,-1]
            content=' '.join(format(x,'.17g') if isinstance(x,float) else str(x) for x in row)+'\n'
            if request.exists():assert request.read_text()==content
            else:request.write_text(content)
            command=[str(binary),str(request),str(output),'1','1e-10',str(qo),str(phio)]
            with slot(f'Native retained-removal case {index+1}/{len(cases)} {label}'):
                assert all(sha(p)==v for p,v in identity['files'].items())
                if receipt_path.exists():
                    receipt=json.loads(receipt_path.read_text());assert receipt['command']==command and receipt['request_sha256']==sha(request) and receipt['output_sha256']==sha(output)
                    assert all(sha(p)==v for p,v in receipt['images'].items())
                else:
                    assert not output.exists(),'Preserve unreceipted native output'
                    start=time.monotonic()
                    with (dest/f'{label}.log').open('w') as log:
                        result=subprocess.run(command,env=dict(os.environ,GENIE='/Users/pbarham/opt/genie-dev'),stdout=log,stderr=subprocess.STDOUT)
                    assert result.returncode==0,'Inspect preserved native log/output'
                    meta,profile,partial,total=parse_native(output)
                    save(receipt_path,{'command':command,'request_sha256':sha(request),'output_sha256':sha(output),'seconds':time.monotonic()-start,'images':{p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}})
                meta,profile,partial,total=parse_native(output)
                assert profile['probe']==case['probe'] and profile['energy']==case['energy'] and profile['binding_mode']==case['binding']
                assert profile['resolved_removal_offset']==case['removal']
                registry=profile['nuclear_registry']
                expected={'LFG-MomentumMax':case['pmax'],'LFG-MomentumCutOff':case['cutoff'],'SRC-Fraction':case['src'],profile['selected_removal_key']:case['removal']}
                assert all(float(registry[k]['value'])==v for k,v in expected.items())
                for key,expected_flag in (('LFG-MomentumDependentErmv',case['momdep']),('LFG-ForcePositiveErmv',case['positive']),('LFG-UseMBDistForNegativeErmv',False)):
                    assert (str(registry[key]['value']).lower() in ('true','1'))==expected_flag
                native_results.append({'value':total['value'],'removal_mean':total['removal_mean'],'removal_second_moment':total['removal_second_moment'],'acceptance':profile['acceptance'],'order':[po,qo,phio],'calls':total['calls']})
            time.sleep(2)
        parameters={key:float(value['value']) for group in ('elastic_registry','axial_registry','registry') for key,value in meta[group].items() if key in w.cc_parameter_keys()};assert len(parameters)==42
        medium=l.Medium(profile['nucleus_mass'],profile['remnant_mass'],profile['isobar_mass'],meta['local_hbarc'],meta['pauli_hbarc'])
        spec=q.Spec(n.Target(12,6,case['probe']>0),case['probe'],case['binding']);local=n.LocalParameters(case['pmax'],case['cutoff'],case['src']);removal=h.RemovalParameters(case['removal'])
        rs=h.RemovalSpec(n.HistogramSpec.at(case['pmax']),case['momdep'],case['positive'])
        options={key:meta[key] for key in ('gf','pion_mass','q2_min')};mass=meta['masses']['2112' if case['probe']>0 else '2212']
        results=[]
        for po,qo in identity['pure_orders']:
            pure_path=dest/f'pure-p{po}-q{qo}.json'
            if pure_path.exists():results.append(json.loads(pure_path.read_text()));continue
            with slot(f'Pure retained-removal case {index+1}/{len(cases)} p{po} q{qo}'):
                assert all(sha(p)==v for p,v in identity['files'].items())
                start=time.monotonic()
                value=jax.jit(lambda:h.expectation(parameters,local,removal,medium,spec,rs,case['energy'],momentum_order=po,angular_order=qo,**options))()
                rule=jax.jit(lambda:hist.local_rule(local,removal,spec.target,mass,0.,rs,order=po,hbarc=medium.local_hbarc))()
                jax.block_until_ready((value,rule));assert bool(rule.valid) and float(value.unresolved_probability)==0
                record={'orders':[po,qo],'value':float(value.total),'status':[int(value.prediction.value_status[0]),int(value.prediction.gradient_status[0])],
                  'removal_mean':float(np.dot(rule.weights,rule.removal)),'removal_second_moment':float(np.dot(rule.weights,np.array(rule.removal)**2)),
                  'acceptance':float(rule.acceptance),'seconds':time.monotonic()-start}
                assert np.isfinite(record['value']);save(pure_path,record);results.append(record);print(record,flush=True)
            time.sleep(2)
        scale=max(abs(native_results[-1]['value']),1e-28)
        checks={'native_relative':abs(results[-1]['value']-native_results[-1]['value'])/scale,
          'native_refinement_relative':abs(native_results[-1]['value']-native_results[0]['value'])/scale,
          'pure_refinement_relative':abs(results[-1]['value']-results[-2]['value'])/scale,
          'measure_absolute':max(abs(results[-1][k]-native_results[-1][k]) for k in ('acceptance','removal_mean','removal_second_moment'))}
        record={'case':case,'native':native_results,'pure':results,'checks':checks,'files':{str(p):sha(p) for p in dest.iterdir() if p.suffix in ('.jsonl','.txt','.json')}}
        save(dest/'checks.json',checks)
        assert checks['native_relative']<3e-8 and checks['native_refinement_relative']<1e-7 and checks['pure_refinement_relative']<1e-7 and checks['measure_absolute']<3e-12,checks
        save(saved,record);progress.append(record);save(out/'progress.json',{'completed':len(progress),'required':len(cases)})
    save(out/'summary.json',{'passed':True,'scope':identity['scope'],'gradient_acceptance':False,'dispatch_acceptance':False,'full_nuclear_QE_acceptance':False,'cases':progress,
        'maximum_native_relative':max(p['checks']['native_relative'] for p in progress),'maximum_pure_refinement_relative':max(p['checks']['pure_refinement_relative'] for p in progress)})
    print('Retained-removal value/refinement pilot complete',flush=True)

if __name__=='__main__':main()
