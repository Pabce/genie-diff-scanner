#!/usr/bin/env python3
"""Checkpointed native radius-node projection of the explicit LocalFGM profile.

This is a raw quadrature pilot. Each completed radius is immutable and reusable;
partial totals, or one fixed rule, do not qualify the full vertex average.
"""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import nuclear_qel_local as local_qel,nuclear_qel_com as qel
from genie_diff_scanner.models import nuclear_general as nuclear,nuclear_radial as radial
from validate_nuclear_histogram_quadrature import slot,save
ROOT=Path(__file__).resolve().parents[1];AUDIT=ROOT/'audit/full-port-execution-2026-10-31'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--radial-order',type=int,default=2);parser.add_argument('--momentum-order',type=int,default=4)
    parser.add_argument('--orientation-order',type=int,default=8);parser.add_argument('--angular-order',type=int,default=32)
    parser.add_argument('--phi-order',type=int,default=16);parser.add_argument('--max-nodes',type=int)
    parser.add_argument('--indices',type=int,nargs='+',help='Operational subset of immutable radius nodes; later resume can fill the rest')
    args=parser.parse_args();out=args.output.resolve();fixed=AUDIT/'nuclear-qel-local';base=AUDIT/'nuclear-qel-radial'
    assert (fixed/'seal.json').exists(),'First seal the fixed-radius dependency'
    assert json.loads((base/'nodes-pilot-v1/summary.json').read_text())['passed']
    node_path=base/f'nodes-pilot-v1/order-{args.radial_order}.json'
    node_receipt=json.loads(node_path.with_suffix('.receipt.json').read_text());assert node_receipt['output_sha256']==sha(node_path)
    nodes=json.loads(node_path.read_text());assert all(sha(p)==v for p,v in node_receipt['images'].items())
    selected=None if args.indices is None else set(args.indices)
    if selected is not None and (not selected or min(selected)<0 or max(selected)>=len(nodes['nodes'])):
        parser.error('Requested radius index is outside the exported rule')
    fixture_path=fixed/'standalone-v1/fixture.json';fixture=json.loads(fixture_path.read_text())
    parameters=fixture['parameters'];medium=local_qel.Medium(*fixture['medium']);spec=qel.Spec(nuclear.Target(12,6,True),14)
    local=nuclear.LocalParameters(1.0005,.70037,.2);rp=radial.RadialParameters(nodes['r0'],.0317)
    rs=radial.RadialSpec(nuclear.HistogramSpec.at(local.pmax),momentum_dependent=True,force_positive=True)
    binary=ROOT/'out/reference/nuclear_qel_local_fixed';build=json.loads((ROOT/'out/reference/nuclear-qel-local-fixed-build.json').read_text())
    assert sha(binary)==build['binary_sha256']
    for key,path in [('source_sha256','reference/nuclear_qel_local_fixed.cxx'),('header_sha256','reference/nuclear_qel_angular_native.h'),('fixed_header_sha256','reference/nuclear_qel_local_fixed_native.h'),('adaptive_wrapper_sha256','reference/nuclear_qel_local.cxx')]:assert sha(ROOT/path)==build[key]
    paths=[Path(__file__),fixture_path,node_path,fixed/'seal.json',base/'nodes-pilot-v1/summary.json']
    paths += [ROOT/'src/genie_diff_scanner/models'/f'{name}.py' for name in ('nuclear_qel_local','nuclear_qel_angular_integral','nuclear_qel_angles','nuclear_qel_com','nuclear_histogram_quadrature','nuclear_general','nuclear_radial','free_weak','elastic_form_factors')]
    identity={'files':{str(p):sha(p) for p in paths},'build':build,'orders':[args.radial_order,args.momentum_order,args.orientation_order,args.angular_order,args.phi_order],'profile':'C12 nu_mu E=.8; SRC=.2, positive momentum-dependent removal, UseNuclearModel and Pauli; explicit overrides'}
    if out.exists():assert args.resume and json.loads((out/'identity.json').read_text())==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    evaluate=jax.jit(lambda radius:local_qel.fixed_radius(parameters,local,rp,medium,spec,rs,.8,radius,
        momentum_order=args.momentum_order,orientation_order=args.orientation_order,
        angular_order=args.angular_order,phi_order=args.phi_order))
    conditional=jax.jit(lambda radius:local_qel.momentum_rule(local,rp,medium,spec,rs,radius,order=args.momentum_order)[0])
    progress=[];fresh=0
    for index,node in enumerate(nodes['nodes']):
        record_path=out/f'node-{index}.json'
        if record_path.exists():
            record=json.loads(record_path.read_text());assert record['node']==node and all(sha(p)==v for p,v in record['files'].items())
            saved_receipt=json.loads((out/f'node-{index}.receipt.json').read_text())
            assert all(sha(p)==v for p,v in saved_receipt['images'].items())
            progress.append(record);continue
        if selected is not None and index not in selected:continue
        if args.max_nodes is not None and fresh>=args.max_nodes:break
        request=out/f'node-{index}.txt';output=out/f'node-{index}.jsonl';receipt_path=out/f'node-{index}.receipt.json'
        text=f'14 12 6 .8 {node["radius"]:.17g} 1.0005 .70037 .2 .0317 1 1 UseNuclearModel {args.momentum_order} {args.orientation_order} -1\n'
        if request.exists():assert request.read_text()==text
        else:request.write_text(text)
        command=[str(binary),str(request),str(output),'1','1e-10',str(args.angular_order),str(args.phi_order)]
        with slot(f'Native radial pilot node {index+1}/{len(nodes["nodes"])}'):
            assert all(sha(p)==v for p,v in identity['files'].items())
            if receipt_path.exists():
                receipt=json.loads(receipt_path.read_text());assert receipt['command']==command and receipt['request_sha256']==sha(request) and receipt['output_sha256']==sha(output)
                assert all(sha(p)==v for p,v in receipt['images'].items())
            else:
                assert not output.exists(),'Unreceipted output preserved'
                start=time.monotonic()
                with (out/f'node-{index}.log').open('w') as log:subprocess.run(command,env=dict(os.environ,GENIE='/Users/pbarham/opt/genie-dev'),stdout=log,stderr=subprocess.STDOUT,check=True)
                native=[json.loads(line) for line in output.read_text().splitlines()]
                save(receipt_path,{'command':command,'request_sha256':sha(request),'output_sha256':sha(output),'seconds':time.monotonic()-start,'images':{p:sha(p) for p in native[0]['loaded_images'] if Path(p).is_file()}})
            native=[json.loads(line) for line in output.read_text().splitlines()];meta,profile=native[:2];total=native[-1]
            actual={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in meta[group].items() if k in parameters};assert actual==parameters
            assert total['complete_momentum_average'] and total['failures']==0 and all(a==b for _,a,b in profile['public_prob_checks'])
            pure=evaluate(node['radius']);rule=conditional(node['radius']);jax.block_until_ready((pure,rule))
            np.testing.assert_allclose(rule.acceptance,profile['acceptance'],rtol=3e-12,atol=2e-14)
            assert np.isfinite(float(pure.total)) and np.isfinite(total['value'])
            record={'index':index,'node':node,'native_value':total['value'],'jax_value':float(pure.total),
                'relative_error':abs(float(pure.total)-total['value'])/max(abs(total['value']),1e-26),
                'native_calls':total['calls'],'files':{str(p):sha(p) for p in (request,output,receipt_path)}}
            save(record_path,record);progress.append(record);fresh+=1
            save(out/'progress.json',{'completed':len(progress),'required':len(nodes['nodes']),'native_partial':sum(row['node']['weight']*row['native_value'] for row in progress),'jax_partial':sum(row['node']['weight']*row['jax_value'] for row in progress)})
            print({k:v for k,v in record.items() if k!='files'},flush=True)
        time.sleep(2)
    complete=len(progress)==len(nodes['nodes'])
    summary={'state':'raw_rule_complete' if complete else 'partial','native_acceptance':False,'gradient_acceptance':False,
        'completed':len(progress),'required':len(nodes['nodes']),'covered_radial_probability':sum(row['node']['weight'] for row in progress),
        'native_partial':sum(row['node']['weight']*row['native_value'] for row in progress),
        'jax_partial':sum(row['node']['weight']*row['jax_value'] for row in progress),
        'maximum_node_relative_difference':max((row['relative_error'] for row in progress),default=None)}
    save(out/'summary.json',summary);print(summary,flush=True)


if __name__=='__main__':main()
