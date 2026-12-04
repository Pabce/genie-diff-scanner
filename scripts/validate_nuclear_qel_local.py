#!/usr/bin/env python3
"""Native fixed-radius LocalFGM boundary/parameter FD with compositional FF evidence.

This qualifies one explicitly declared conditional-radius profile, not the full
NewQEL vertex average. Native physics points are linked GENIE calls; numerical
acceptance requires independent angular and momentum refinement evidence.
"""
import argparse,hashlib,json,math,os,subprocess,time
from pathlib import Path
import numpy as np
from validate_nuclear_histogram_quadrature import slot as base_slot,save
from contextlib import contextmanager
@contextmanager
def slot(label):
    with base_slot(label):yield
    time.sleep(2)
ROOT=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
AUDIT=ROOT/'audit/full-port-execution-2026-10-31';BASE=AUDIT/'nuclear-qel-local'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    out=args.output.resolve();binary=ROOT/'out/reference/nuclear_qel_local_fixed'
    build=json.loads((ROOT/'out/reference/nuclear-qel-local-fixed-build.json').read_text());assert build['binary_sha256']==sha(binary)
    for key,path in [('source_sha256','reference/nuclear_qel_local_fixed.cxx'),('header_sha256','reference/nuclear_qel_angular_native.h'),('fixed_header_sha256','reference/nuclear_qel_local_fixed_native.h'),('adaptive_wrapper_sha256','reference/nuclear_qel_local.cxx')]:assert build[key]==sha(ROOT/path)
    prior=json.loads((BASE/'native-pilot-v3/identity.json').read_text())
    for group in ('native_sources','xml','pdg'):
        for p,digest in prior[group].items():assert sha(p)==digest
    ff=json.loads((BASE/'ff-refinement-v1/summary.json').read_text());nuc=json.loads((BASE/'nuclear-refinement-v1/summary.json').read_text());assert ff['passed'] and nuc['passed']
    for folder in ('ff-refinement-v1','nuclear-refinement-v1'):
        for path,digest in json.loads((BASE/folder/'identity.json').read_text()).items():assert sha(path)==digest
    oracle=json.loads((BASE/'fixed-native-oracle-v2/summary.json').read_text());assert oracle['passed']
    fixed=json.loads((BASE/'fixed-local-pilot-v1/summary.json').read_text());assert max(fixed['jax_relative_errors'])<3e-7 and max(fixed['angular_refinement'])<2e-8 and fixed['outer_refinement']<3e-7
    source_names=('nuclear_qel_local','nuclear_qel_angular_integral','nuclear_qel_angles','nuclear_qel_com','nuclear_histogram_quadrature','nuclear_general','nuclear_radial','free_weak','elastic_form_factors')
    processing={f'src/genie_diff_scanner/models/{name}.py':sha(ROOT/f'src/genie_diff_scanner/models/{name}.py') for name in source_names};processing['scripts/validate_nuclear_qel_local.py']=sha(__file__)
    dependencies=[BASE/f'{name}/summary.json' for name in ('ff-refinement-v1','nuclear-refinement-v1','fixed-native-oracle-v2','fixed-local-pilot-v1')]
    dependencies += [AUDIT/'nuclear-qel-angles/integrals-qualified-v2/seal.json',AUDIT/'nuclear-qel-angles/integrals-checked-status-v1/seal.json']
    identity={'build':build,'sources':processing,'native_sources':prior['native_sources'],'xml':prior['xml'],'pdg':prior['pdg'],'dependencies':{str(p.relative_to(ROOT)):sha(p) for p in dependencies},'profile':{'probe':14,'target':[12,6],'energy':.8,'radius':1.3,'pmax':1.0005,'cutoff':.70037,'SRC':.2,'removal':.0317,'momentum_dependent':True,'force_positive':True,'binding':'UseNuclearModel','pauli':True},'orders':{'momentum_per_piece':32,'orientation_per_panel':16,'angular_comparison':[[32,16],[64,32]],'standalone_strong_momentum':64,'standalone_orientation':24},'gates':{'native_value':3e-7,'native_fd_scaled':5e-5,'native_gradient_refinement':5e-5},'finite_difference_fractions':{'pmax':[5e-5,1.5e-5],'other':[1e-4,3e-5]},'ff_bridge':'All42 integrated standalone gradients refined; independent native FF/angular source evidence, plus four representative integrated native FD coordinates. Outer weights and boundaries take no FF/rate coordinates.'}
    if out.exists():assert args.resume and json.loads((out/'identity.json').read_text())==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    reference=json.loads((BASE/'fixed-local-pilot-v1/p32-c16-q64-phi32.receipt.json').read_text());basepath=BASE/'fixed-local-pilot-v1/p32-c16-q64-phi32.jsonl'
    assert sha(basepath)==reference['output_sha256'] and all(sha(p)==v for p,v in reference['images'].items())
    rows=[json.loads(line) for line in basepath.read_text().splitlines()];meta=rows[0];basevalue=rows[-1]['value'];profile=next(r for r in rows if r.get('type')=='profile')
    keys=set(ff['results'][0]['gradient']);parameters={key:float(value['value']) for name in ('elastic_registry','axial_registry','registry') for key,value in meta[name].items() if key in keys};assert set(parameters)==keys and len(keys)==42
    coordinates={'pmax':1.0005,'cutoff':.70037,'src':.2,'removal':.0317,'energy':.8,'radius':1.3};indices={'energy':3,'radius':4,'pmax':5,'cutoff':6,'src':7,'removal':8}
    xmlkeys={'pmax':'LFG-MomentumMax','cutoff':'LFG-MomentumCutOff','src':'SRC-Fraction','removal':profile['selected_removal_key']}
    representatives=('QEL-CC-XSecScale','BBA07-Gep-p2','QEL-Ma','AnomMagnMoment-P')
    nominal_text=(BASE/'fixed-local-pilot-v1/p32-c16-q64-phi32.txt').read_text()
    def histogram_cell(prof):
        registry=prof['nuclear_registry'];pmax=float(registry['LFG-MomentumMax']['value']);cutoff=float(registry['LFG-MomentumCutOff']['value']);offset=float(registry[prof['selected_removal_key']]['value'])
        kf=prof['kf'];mass=meta['masses']['2112'];count=int(1000*pmax);fill=pmax/(count-1)
        cap=math.sqrt((math.sqrt(mass*mass+kf*kf)+offset)**2-mass*mass)
        return [count,math.floor(kf/fill),math.floor(cutoff/fill),math.floor(cap/(pmax/count))]
    baseline_cell=histogram_cell(profile)
    save(out/'domain.json',{'native_histogram_cell':baseline_cell,'fields':['bin_count','kf_fill_interval','cutoff_fill_interval','positive_cap_bin'],'all_native_fd_cases_must_preserve_cell':True,'pmax_fractions':[5e-5,1.5e-5],'other_fractions':[1e-4,3e-5]})
    def native(label,key,value,qorder,phiorder):
        text=nominal_text;overrides=[]
        if key in indices:
            fields=text.split();fields[indices[key]]=format(value,'.17g');text=' '.join(fields)+'\n'
        else:overrides=[key+'='+format(value,'.17g')]
        name=f'{label}-q{qorder}-phi{phiorder}';request=out/(name+'.txt');dest=out/(name+'.jsonl');receipt_path=out/(name+'.receipt.json')
        if request.exists():assert request.read_text()==text
        else:request.write_text(text)
        command=[str(binary),str(request),str(dest),'1','1e-10',str(qorder),str(phiorder),*overrides]
        if receipt_path.exists():
            receipt=json.loads(receipt_path.read_text());assert receipt['command']==command and receipt['request_sha256']==sha(request) and receipt['output_sha256']==sha(dest);assert all(sha(p)==v for p,v in receipt['images'].items())
        else:
            assert not dest.exists(),'Unreceipted output preserved'
            with slot('Native conditional-radius FD '+name):
                assert all(sha(ROOT/p)==digest for p,digest in processing.items());start=time.monotonic()
                with (out/(name+'.log')).open('w') as log:
                    process=subprocess.Popen(command,env=dict(os.environ,GENIE='/Users/pbarham/opt/genie-dev'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                    for line in process.stdout:
                        log.write(line)
                        if line.startswith('Fixed-radius') and any(f'momentum {n}/' in line for n in (1,16,32,48,64)):print(line.rstrip(),flush=True)
                    assert process.wait()==0
                parsed=[json.loads(line) for line in dest.read_text().splitlines()]
                save(receipt_path,{'command':command,'request_sha256':sha(request),'output_sha256':sha(dest),'seconds':time.monotonic()-start,'images':{p:sha(p) for p in parsed[0]['loaded_images'] if Path(p).is_file()}})
        parsed=[json.loads(line) for line in dest.read_text().splitlines()];actual={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in parsed[0][group].items() if k in keys}
        expected=dict(parameters)
        if key not in indices:expected[key]=value
        assert actual==expected,'Resolved FF consumer mismatch'
        prof=next(row for row in parsed if row.get('type')=='profile')
        if key in xmlkeys:assert float(prof['nuclear_registry'][xmlkeys[key]]['value'])==value
        if key in ('energy','radius'):assert prof[key]==value
        assert histogram_cell(prof)==baseline_cell,'Finite-difference stencil crossed native histogram topology'
        assert all(a==b for _,a,b in prof['public_prob_checks'])
        final=parsed[-1];assert final['complete_momentum_average'] and final['failures']==0 and np.isfinite(final['value'])
        return final['value']
    checks=[]
    for key in (*coordinates,*representatives):
        base=coordinates[key] if key in coordinates else parameters[key];step_scale=max(abs(base),.1)
        expected=nuc['results'][0]['gradient'][key] if key in coordinates else ff['results'][0]['gradient'][key]
        strong=nuc['results'][1]['gradient'][key] if key in coordinates else ff['results'][1]['gradient'][key]
        # The larger generic pmax stencil would cross a positive-removal
        # histogram edge; both pmax stencils remain inside that live cell.
        for fraction in ((5e-5,1.5e-5) if key=='pmax' else (1e-4,3e-5)):
            step=fraction*step_scale;derivatives=[]
            for qorder,phiorder in ((32,16),(64,32)):
                pair=[native(f'{key}-{fraction}-{sign}',key,base+sign*step,qorder,phiorder) for sign in (-1,1)]
                derivatives.append((pair[1]-pair[0])/(2*step))
            error=abs(derivatives[1]-expected)*step_scale/max(abs(basevalue),1e-26)
            strong_error=abs(derivatives[1]-strong)*step_scale/max(abs(basevalue),1e-26)
            refine=abs(derivatives[1]-derivatives[0])*step_scale/max(abs(basevalue),1e-26)
            record={'key':key,'step':step,'native_fd':derivatives[1],'native_coarse_fd':derivatives[0],'standalone_ad':expected,'standalone_strong_ad':strong,'native_scaled_error':error,'strong_scaled_error':strong_error,'native_gradient_refinement':refine};checks.append(record);save(out/'progress.json',checks);print(record,flush=True)
            assert max(error,strong_error,refine)<5e-5
    assert all(sha(ROOT/p)==digest for p,digest in processing.items())
    summary={'passed':True,'scope':'C12 nu_mu E=.8GeV,r=1.3fm conditional LocalFGM fixed-radius integral only','native_fd_coordinates':10,'native_fd_steps':2,'direct_nuclear_and_geometry':list(coordinates),'representative_ff':list(representatives),'compositional_ff_coordinates':42,'all42_integrated_gradient_refinement':ff['max_gradient_refinement'],'nuclear_gradient_refinement':nuc['max_gradient_refinement'],'checks':checks,'remaining':['Vertex-radius average and its r0 control not qualified','Native high-energy zero-momentum single-draw branch separate','Other targets/flavors/discrete binding and positive-removal profiles require separate folded validation','Event proposal/acceptance weighting is not this native Integral measure']}
    save(out/'summary.json',summary)
if __name__=='__main__':main()
