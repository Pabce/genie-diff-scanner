#!/usr/bin/env python3
"""Qualify fixed Gaussian native angular projection against the sealed adaptive oracle."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
from validate_nuclear_histogram_quadrature import slot as base_slot,save
from contextlib import contextmanager
@contextmanager
def slot(label):
    with base_slot(label):yield
    time.sleep(2)
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--resume',action='store_true');parser.add_argument('--reuse-native',type=Path);args=parser.parse_args()
    out=args.output.resolve();seed=ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-angles/integrals-qualified-v2'
    prior=json.loads((seed/'identity.json').read_text());build=json.loads((ROOT/'out/reference/nuclear-qel-angular-fixed-build.json').read_text());binary=ROOT/'out/reference/nuclear_qel_angular_fixed'
    assert build['source_sha256']==sha(ROOT/'reference/nuclear_qel_angular_fixed.cxx') and build['binary_sha256']==sha(binary)
    assert build['header_sha256']==sha(ROOT/'reference/nuclear_qel_angular_native.h') and build['fixed_header_sha256']==sha(ROOT/'reference/nuclear_qel_local_fixed_native.h')
    native={p:v for p,v in prior['sources'].items() if '/genie-dev/' in p}
    for group in (native,prior['xml'],prior['pdg']):
        for p,digest in group.items():assert sha(p)==digest
    selected={'QEL-CC-XSecScale','QEL-Ma','BBA07-Gep-p2','AnomMagnMoment-P'};labels=['baseline-1e-10'];xml={}
    for p in sorted(seed.glob('xml-*.receipt.json')):
        receipt=json.loads(p.read_text());override=receipt['command'][-1];key=override.split('=')[0]
        if key in selected:
            label=p.name.removesuffix('.receipt.json');labels.append(label);xml[label]=(key,float(override.split('=')[1]))
    assert len(labels)==17
    prior_receipts={}
    for label in labels:
        receipt=json.loads((seed/(label+'.receipt.json')).read_text());assert receipt['request_sha256']==sha(seed/(label+'.txt')) and receipt['output_sha256']==sha(seed/(label+'.jsonl'))
        assert all(sha(p)==v for p,v in receipt['images'].items());prior_receipts[label]=receipt
    identity={'build':build,'script_sha256':sha(__file__),'native_sources':native,'xml':prior['xml'],'pdg':prior['pdg'],'prior_identity_sha256':sha(seed/'identity.json'),'prior_receipts':{label:sha(seed/(label+'.receipt.json')) for label in labels},'orders':[[32,16],[64,32]],'gates':{'value_relative':2e-8,'gradient_scaled':5e-6},'scope':'Development fixed-rule oracle; independent cubic linear-Q2 map and ordinary phi; no per-call error bound'}
    native_root=args.reuse_native.resolve() if args.reuse_native else out
    if args.reuse_native:
        previous=json.loads((native_root/'identity.json').read_text())
        assert all(previous[k]==identity[k] for k in ('build','native_sources','xml','pdg','prior_identity_sha256','prior_receipts','orders','gates','scope'))
        identity['native_reuse']={'directory':str(native_root),'identity_sha256':sha(native_root/'identity.json')}
    if out.exists():assert args.resume and json.loads((out/'identity.json').read_text())==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    results={};checks=[]
    for label in labels:
        expected=[json.loads(line) for line in (seed/(label+'.jsonl')).read_text().splitlines()]
        original=prior_receipts[label]
        for qorder,phiorder in ((32,16),(64,32)):
            name=f'{label}-q{qorder}-phi{phiorder}';path=native_root/(name+'.jsonl');receipt_path=native_root/(name+'.receipt.json');request=seed/(label+'.txt')
            command=[str(binary),str(request),str(path),'1','1e-10',str(qorder),str(phiorder),*original['command'][5:]]
            if receipt_path.exists():
                receipt=json.loads(receipt_path.read_text());assert receipt['command']==command and receipt['output_sha256']==sha(path) and receipt['request_sha256']==sha(request);assert all(sha(p)==v for p,v in receipt['images'].items())
            else:
                assert not args.reuse_native,'Native reuse requires every immutable receipt'
                assert not path.exists(),'Unreceipted output preserved'
                with slot('Fixed native angular '+name):
                    assert sha(binary)==build['binary_sha256'];start=time.monotonic()
                    with (out/(name+'.log')).open('w') as stream:subprocess.run(command,env=dict(os.environ,GENIE='/Users/pbarham/opt/genie-dev'),stdout=stream,stderr=subprocess.STDOUT,check=True)
                    rows=[json.loads(line) for line in path.read_text().splitlines()]
                    save(receipt_path,dict(command=command,output_sha256=sha(path),request_sha256=sha(request),seconds=time.monotonic()-start,images={p:sha(p) for p in rows[0]['loaded_images'] if Path(p).is_file()}))
            rows=[json.loads(line) for line in path.read_text().splitlines()];assert len(rows)==len(expected) and all(r['integration_failures']==0 for r in rows[1:])
            values=np.array([r['value'] for r in rows[1:]]);reference=np.array([r['value'] for r in expected[1:]])
            assert np.isfinite(values).all();error=float(np.max(abs(values-reference)/np.maximum(abs(reference),1e-26)))
            result={'label':label,'qorder':qorder,'phiorder':phiorder,'max_relative_error':error,'native_calls':sum(r['native_calls'] for r in rows[1:]),'value_cases':len(values)}
            checks.append(result);results[(label,qorder)]=values;save(out/'progress.json',checks);print(result,flush=True)
    gradients=[]
    for key in sorted(selected):
        matching=[label for label in xml if xml[label][0]==key]
        def fraction_of(label):
            # A scientific-notation exponent can itself contain a minus sign.
            return float(label.split('-',2)[2].removesuffix('--1').removesuffix('-1'))
        steps=sorted(set(fraction_of(label) for label in matching))
        for fraction in steps:
            minus=next(label for label in matching if label.endswith('--1') and fraction_of(label)==fraction)
            plus=minus.removesuffix('--1')+'-1';delta=xml[plus][1]-xml[minus][1]
            coarse=(results[(plus,32)]-results[(minus,32)])/delta;fine=(results[(plus,64)]-results[(minus,64)])/delta
            reference=[]
            for label in (minus,plus):reference.append(np.array([json.loads(line)['value'] for line in (seed/(label+'.jsonl')).read_text().splitlines()[1:]]))
            native_fd=(reference[1]-reference[0])/delta;nominal=(reference[1]+reference[0])/2;parameter_scale=max(abs((xml[plus][1]+xml[minus][1])/2),.1)
            scale=np.maximum(abs(nominal),1e-26)
            gradients.append({'key':key,'step':delta/2,'native_adaptive_scaled_error':float(np.max(abs(fine-native_fd)*parameter_scale/scale)),'refinement_scaled_error':float(np.max(abs(fine-coarse)*parameter_scale/scale))})
    strong=max(row['max_relative_error'] for row in checks if row['qorder']==64)
    refinement=max(float(np.max(abs(results[(label,64)]-results[(label,32)])/np.maximum(abs(results[(label,64)]),1e-26))) for label in labels)
    passed=strong<2e-8 and refinement<2e-8 and all(max(g['native_adaptive_scaled_error'],g['refinement_scaled_error'])<5e-6 for g in gradients)
    save(out/'summary.json',dict(passed=passed,checks=checks,gradients=gradients,max_strong_relative_error=strong,max_value_refinement=refinement,active_xml_controls=sorted(selected),native_reused=len(checks) if args.reuse_native else 0,native_new=0 if args.reuse_native else len(checks),support_scope='Recorded14 baseline fixed states plus3states per XML setting; full moving-state closure separate'))
    assert passed
if __name__=='__main__':main()
