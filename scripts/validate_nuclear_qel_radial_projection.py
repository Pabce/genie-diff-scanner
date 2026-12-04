#!/usr/bin/env python3
"""Independent coarse native radial projection, with immutable node reuse.

Eight-radius native batches amortize initialization and release the shared
compute lock after their pure comparison. This is a matched-rule value study;
completion does not establish radial/inner convergence or gradients.
"""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_qel_local as l,nuclear_qel_com as q
from genie_diff_scanner.models import nuclear_general as n,nuclear_radial as r
from validate_nuclear_histogram_quadrature import slot,save

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'audit/full-port-execution-2026-10-31'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--max-batches',type=int,help='Operational limit; does not change scientific identity')
    args=parser.parse_args();out=args.output.resolve()
    base=AUDIT/'nuclear-qel-radial';prior=base/'native-nodes-pilot-v1'
    previous=read(prior/'identity.json')
    assert previous['orders']==[2,4,8,32,16]
    assert all(sha(p)==v for p,v in previous['files'].items())
    fixture_path=AUDIT/'nuclear-qel-local/standalone-v1/fixture.json'
    fixture=read(fixture_path);parameters=fixture['parameters'];medium=l.Medium(*fixture['medium'])
    node_path=base/'nodes-pilot-v1/order-2.json';nodes=read(node_path)['nodes'];assert len(nodes)==782
    node_receipt=node_path.with_suffix('.receipt.json');nr=read(node_receipt)
    assert nr['output_sha256']==sha(node_path) and all(sha(p)==v for p,v in nr['images'].items())
    binary=ROOT/'out/reference/nuclear_qel_local_fixed';build=previous['build']
    assert sha(binary)==build['binary_sha256']
    for key,path in [('source_sha256','reference/nuclear_qel_local_fixed.cxx'),
                     ('header_sha256','reference/nuclear_qel_angular_native.h'),
                     ('fixed_header_sha256','reference/nuclear_qel_local_fixed_native.h'),
                     ('adaptive_wrapper_sha256','reference/nuclear_qel_local.cxx')]:
        assert sha(ROOT/path)==build[key]
    paths=[Path(__file__),prior/'identity.json',prior/'summary.json',node_receipt]
    files=dict(previous['files']);files.update({str(p):sha(p) for p in paths})
    # Bind every production dependency recorded by the sealed fixed-radius
    # standalone fixture, including its shared numerical/status providers.
    standalone_path=AUDIT/'nuclear-qel-local/standalone-v1/receipt.json'
    standalone=read(standalone_path);assert standalone['passed']
    files[str(standalone_path)]=sha(standalone_path)
    files.update(standalone['results']['loaded_package_sources'])
    runtime=read(AUDIT/'nuclear-qel-local/qualification-v1/identity.json')
    for group in ('native_sources','xml','pdg'):files.update(runtime[group])
    assert all(sha(p)==v for p,v in files.items())
    identity={'files':files,'build':build,'orders':previous['orders'],'batch_size':8,
              'profile':previous['profile'],'jax_version':jax.__version__,'numpy_version':np.__version__,
              'scope':'Complete order2 radial projection at p4/c8/q32/phi16; raw numerical rule, no convergence or gradient acceptance'}
    if out.exists():assert args.resume and read(out/'identity.json')==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    spec=q.Spec(n.Target(12,6,True),14);local=n.LocalParameters(1.0005,.70037,.2)
    rp=r.RadialParameters(1.4,.0317)
    rs=r.RadialSpec(n.HistogramSpec.at(local.pmax),momentum_dependent=True,force_positive=True)
    evaluate=jax.jit(lambda radii:jax.lax.map(lambda radius:l.fixed_radius(parameters,local,rp,medium,spec,rs,.8,radius,
        momentum_order=4,orientation_order=8,angular_order=32,phi_order=16),radii))
    conditional=jax.jit(lambda radius:l.momentum_rule(local,rp,medium,spec,rs,radius,order=4)[0])
    records={}
    for index,node in enumerate(nodes):
        current=out/f'node-{index}.json';old=prior/f'node-{index}.json'
        if current.exists():record=read(current)
        elif old.exists():
            record=read(old);receipt=read(prior/f'node-{index}.receipt.json')
            assert record['node']==node and all(sha(p)==v for p,v in record['files'].items())
            assert all(sha(p)==v for p,v in receipt['images'].items())
            record={**record,'reused_from':str(old),'origin_sha256':sha(old)}
            save(current,record)
        else:continue
        assert record['node']==node and all(sha(p)==v for p,v in record['files'].items())
        if 'reused_from' in record:assert sha(record['reused_from'])==record['origin_sha256']
        receipt=read(next(p for p in record['files'] if p.endswith('.receipt.json')))
        assert all(sha(p)==v for p,v in receipt['images'].items())
        records[index]=record
    def progress():
        return {'completed':len(records),'required':len(nodes),
          'covered_radial_probability':sum(v['node']['weight'] for v in records.values()),
          'native_partial':sum(v['node']['weight']*v['native_value'] for v in records.values()),
          'jax_partial':sum(v['node']['weight']*v['jax_value'] for v in records.values())}
    save(out/'progress.json',progress())
    missing=[i for i in range(len(nodes)) if i not in records]
    for batch,start in enumerate(range(0,len(missing),8)):
        if args.max_batches is not None and batch>=args.max_batches:break
        indices=missing[start:start+8];label='batch-'+'-'.join(map(str,indices))
        request=out/(label+'.txt');output=out/(label+'.jsonl');rpfile=out/(label+'.receipt.json')
        content=''.join(f'14 12 6 .8 {nodes[i]["radius"]:.17g} 1.0005 .70037 .2 .0317 1 1 UseNuclearModel 4 8 -1\n' for i in indices)
        if request.exists():assert request.read_text()==content
        else:request.write_text(content)
        command=[str(binary),str(request),str(output),'1','1e-10','32','16']
        with slot(f'Native full coarse radial projection {len(records)}/{len(nodes)}; nodes {indices}'):
            assert all(sha(p)==v for p,v in files.items())
            if rpfile.exists():
                receipt=read(rpfile)
                assert receipt['command']==command and receipt['request_sha256']==sha(request) and receipt['output_sha256']==sha(output)
                assert all(sha(p)==v for p,v in receipt['images'].items())
            else:
                assert not output.exists(),'Unreceipted output retained for inspection'
                begin=time.monotonic()
                with (out/(label+'.log')).open('w') as log:
                    subprocess.run(command,env=dict(os.environ,GENIE='/Users/pbarham/opt/genie-dev'),stdout=log,stderr=subprocess.STDOUT,check=True)
                rows=[json.loads(line) for line in output.read_text().splitlines()]
                receipt={'command':command,'indices':indices,'request_sha256':sha(request),'output_sha256':sha(output),
                  'seconds':time.monotonic()-begin,'images':{p:sha(p) for p in rows[0]['loaded_images'] if Path(p).is_file()}}
                save(rpfile,receipt)
            rows=[json.loads(line) for line in output.read_text().splitlines()];meta=rows[0]
            actual={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in meta[group].items() if k in parameters}
            assert actual==parameters
            profiles=[row for row in rows[1:] if row['type']=='profile'];totals=[row for row in rows[1:] if row['type']=='integral']
            assert len(profiles)==len(totals)==len(indices)
            radii=[nodes[i]['radius'] for i in indices];padded=np.pad(radii,(0,8-len(radii)),mode='edge')
            pure=evaluate(jnp.asarray(padded));jax.block_until_ready(pure)
            values=np.asarray(pure.values)[:len(indices),0];statuses=np.asarray(pure.value_status)[:len(indices),0]
            assert np.isfinite(values).all() and np.isin(statuses,[0,1]).all()
            for position,(index,profile,total) in enumerate(zip(indices,profiles,totals)):
                assert profile['case']==total['case']==position
                assert profile['radius']==radii[position] and profile['energy']==.8
                assert total['complete_momentum_average'] and total['failures']==0
                assert all(a==b for _,a,b in profile['public_prob_checks'])
                reg=profile['nuclear_registry']
                for key,value in {'LFG-MomentumMax':1.0005,'LFG-MomentumCutOff':.70037,'SRC-Fraction':.2,profile['selected_removal_key']:.0317}.items():
                    assert float(reg[key]['value'])==value
                rule=conditional(radii[position]);jax.block_until_ready(rule)
                np.testing.assert_allclose(rule.acceptance,profile['acceptance'],rtol=3e-12,atol=2e-14)
                assert np.isfinite(total['value'])
                record={'index':index,'node':nodes[index],'native_value':total['value'],'jax_value':float(values[position]),
                  'relative_error':abs(float(values[position])-total['value'])/max(abs(total['value']),1e-26),
                  'native_calls':total['calls'],'batch_case':position,'files':{str(p):sha(p) for p in (request,output,rpfile)}}
                save(out/f'node-{index}.json',record);records[index]=record
            save(out/'progress.json',progress());print(progress(),flush=True)
        time.sleep(2)
    summary={**progress(),'state':'raw_rule_complete' if len(records)==len(nodes) else 'partial',
       'native_acceptance':False,'gradient_acceptance':False,'scope':identity['scope'],
       'maximum_node_relative_difference':max(v['relative_error'] for v in records.values()),
       'reused_nodes':sum('reused_from' in v for v in records.values())}
    if len(records)==len(nodes):summary['full_rule_relative_difference']=abs(summary['jax_partial']/summary['native_partial']-1)
    save(out/'summary.json',summary);print(summary,flush=True)


if __name__=='__main__':main()
