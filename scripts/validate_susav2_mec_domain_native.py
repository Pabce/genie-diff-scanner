#!/usr/bin/env python3
"""Native-generated full-domain Gauss geometry, observed rows and XML checks."""
from pathlib import Path
import argparse, math
import numpy as np
from susav2_mec_domain_common import ROOT,GENIE,BASE,read,sha,verify,slot
from direct_native_campaign import DirectCampaign,digest
from genie_diff_scanner.inventory.native import atomic_json

from susav2_mec_domain_common import override_key

def chunks(counts,maximum):
    first=0;count=0
    for i,n in enumerate(counts):
        if n>maximum:raise ValueError('One native panel exceeds declared chunk budget')
        if count+n>maximum and i>first:
            yield first,i-first,count
            first=i;count=0
        count+=n
    if first<len(counts):yield first,len(counts)-first,count

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--phase',required=True,choices=['preflight','pilot','fd']);ap.add_argument('--out',type=Path,default=BASE/'native-v1');args=ap.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);pilot=BASE/'pure-v2'
    assert read(pilot/'summary.json')['passed'];pi=read(pilot/'processing-identity.json');verify(pi['sources'])
    build=BASE/'observer-v1/build.json';bi=read(build);verify(bi['sources']);verify(bi['binary'])
    files={str(p):sha(p) for p in [Path(__file__).resolve(),ROOT/'scripts/direct_native_campaign.py',ROOT/'reference/susav2_mec_default_domain.cxx',ROOT/'reference/catalogue_json.h',build]}
    files|=pi['sources']|bi['sources']
    refs=[pilot/n for n in ('inputs.json','pure-4.json','pure-8.json','summary.json','processing-identity.json')]
    identity=dict(sources=files,input_files={str(p):sha(p) for p in refs},orders=[2,4],maximum_nodes_per_profile_order=12000000,maximum_nodes_per_chunk=250000,cap=320000,value_gate=3e-6,fd_gate=3e-5,fractions=[1e-3,5e-4],node_reconstruction_gate=3e-11,timeout_seconds_per_chunk=120)
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity,'Fresh versioned directory required after source/setting changes'
    atomic_json(ip,identity)
    old=read(ROOT/'audit/full-port-execution-2026-10-31/mec-general/susa-v1/identity.json')
    native_files=[Path(p) for p in old['files'] if '/out/reference/' not in p]+[Path(p) for p in files]
    native_files += [GENIE/'src/Physics/Multinucleon/XSection/MECXSec.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Physics/Multinucleon/EventGen/MECInteractionListGenerator.cxx']
    native=DirectCampaign(out,ROOT/'out/reference/susav2_mec_default_domain',native_files,genie=GENIE,timeout=identity['timeout_seconds_per_chunk'],native_profile='Ar40_EM_inclusive_MEC_full_default_MECXSec_rectangle_native_tensor_cells_Gauss2to4;every_q0_q3_weight_actual_density_observed;no_stochastic_Integral')
    fixtures=[read(pilot/'inputs.json')]
    def validate_header(case,h,v,overrides):
        assert h['algorithm']=='genie::SuSAv2MECPXSec' and h['config']=='Default'
        assert not h['interaction_list_registry']['SetDiNucleonCodeEM']['value']
        assert h['interaction_list_registry']['is-EM']['value']
        assert h['integrator_algorithm']=='genie::MECXSec' and h['integrator_configuration']=='Default'
        assert 'QvalueShifterAlg' not in h['registry'] and 'shifter_registry' not in h
        assert v['status']==0 and v['error_estimate'] is None and v['above_threshold']
        assert v['target_z']==18 and v['target_n']==22 and v['inclusive_interaction_count']==1
        assert v['guard_energy']==case['energy']==1 and v['incoming_momentum']==(1-case['constants']['incident_mass']**2)**.5
        assert v['cosine_lower']==-1 and v['lepton_energy_lower']==v['final_mass'] and v['optional_qshift']==0
        assert v['applied_q2_cut']==h['em_q2_min']==overrides.get('cut:EM-Q2-min',.02)
        assert h['optional_kinematics_added']==('cut:EM-Q2-min' in overrides)
        for key in case['keys']:
            expected=overrides.get(override_key(key),case['parameters'][key])
            if key.startswith('FermiMomentumTable::'):
                assert v['kf_reference' if key.endswith('=1000060120') else 'kf_target']==expected
            elif key=='EM-Q2-min':assert v['applied_q2_cut']==expected
            else:assert (h['integrator_registry'] if key=='NSV-Q3Max' else h['registry'])[key]['value']==expected
        for key in ('incident_mass','final_mass'):assert v[key]==case['constants'][key]
        threshold=v['final_mass']
        assert abs(threshold-v['native_threshold'])<1e-15
        assert v['q3max']==overrides.get('integrator:NSV-Q3Max',2.)
        assert len(v['outer_edges'])==v['total_panels']+1 and len(v['panel_nodes'])==v['total_panels']
        assert sum(v['panel_nodes'])==v['planned_total_nodes']<=identity['maximum_nodes_per_profile_order']
        assert np.all(np.diff(v['outer_edges'])>0)
    def observe(case,order,overrides,label,preflight_only=False):
        folder=out/label;folder.mkdir(exist_ok=True)
        preflight_row=[1000180400,11,0,1.,-order,0,0,identity['maximum_nodes_per_profile_order']]
        with slot(label+' native geometry preflight'):
            raw=native('Default',[preflight_row],overrides)
        h,plan=raw;validate_header(case,h,plan,overrides);assert plan['preflight'] and plan['calls']==0 and plan['node_file'] is None
        atomic_json(folder/'preflight.json',raw)
        chunk_plan=list(chunks(plan['panel_nodes'],identity['maximum_nodes_per_chunk']))
        atomic_json(folder/'chunk-plan.json',dict(preflight_sha256=sha(folder/'preflight.json'),request=preflight_row,overrides=overrides,planned_nodes=plan['planned_total_nodes'],chunks=chunk_plan))
        print('Native full-domain preflight',label,'panels',plan['total_panels'],'nodes',plan['planned_total_nodes'],'chunks',len(chunk_plan),flush=True)
        if preflight_only:return dict(name=case['name'],order=order,nodes=plan['planned_total_nodes'],chunks=len(chunk_plan))
        records=[]
        for index,(first,count,expected_nodes) in enumerate(chunk_plan):
            row=[1000180400,11,0,1.,order,first,count,identity['cap']]
            with slot(f'{label} observed chunk {index+1}/{len(chunk_plan)}'):
                raw=native('Default',[row],overrides)
                h,v=raw;validate_header(case,h,v,overrides)
                assert not v['preflight'] and v['first_panel']==first and v['panel_count']==count
                assert v['calls']==v['selected_nodes']==expected_nodes<=.8*identity['cap']
                assert v['outer_edges']==plan['outer_edges'] and v['panel_nodes']==plan['panel_nodes']
                path=Path(v['node_file']);node_hash=sha(path)
                observed=np.fromfile(path,dtype=np.float64).reshape((-1,4))
                assert len(observed)==expected_nodes and path.stat().st_size==expected_nodes*32 and np.isfinite(observed).all()
                q0,q3,weight,density=observed.T
                assert np.all(weight>0) and np.all((q0>v['q0_lower'])&(q0<v['q0_upper']))
                k=np.sqrt((1-q0)**2-v['final_mass']**2)
                cosine=(1+k*k-q3*q3)/(2*k)
                assert np.all((cosine>=-1-1e-12)&(cosine<=1+1e-12)) and np.all(q3*q3-q0*q0>=v['applied_q2_cut']-1e-13)
                reconstructed=math.fsum((weight*density).tolist());measure=math.fsum(weight.tolist())
                error=abs(reconstructed-v['value'])/max(abs(reconstructed),1e-30);assert error<identity['node_reconstruction_gate']
                assert abs(measure-v['guard_measure'])<3e-11*max(abs(measure),1e-30)
                verify(files)
                record=dict(passed=True,index=index,request=row,overrides=overrides,nodes=expected_nodes,nodes_path=str(path),nodes_sha256=node_hash,value=reconstructed,native_accumulation=v['value'],accumulation_scaled_error=error,guard_measure=measure,headroom=1-v['calls']/v['cap'],raw=raw,request_digest=digest(dict(row=row,overrides=overrides,identity=native.identity_hash)))
                atomic_json(folder/f'chunk-{index:03}.json',record);records.append(record)
            print('Native observed full-domain checkpoint',label,index+1,'nodes',expected_nodes,'value',reconstructed,flush=True)
        assert sum(r['nodes'] for r in records)==plan['planned_total_nodes']
        result=dict(passed=True,name=case['name'],order=order,value=math.fsum(r['value'] for r in records),nodes=sum(r['nodes'] for r in records),chunks=len(records),chunk_hashes={str(folder/f'chunk-{i:03}.json'):sha(folder/f'chunk-{i:03}.json') for i in range(len(records))},overrides=overrides)
        atomic_json(folder/'summary.json',result);return result
    try:
        if args.phase in ('preflight','pilot'):
            # Guard regression: a source-valid but very large live removal shift
            # empties tensor support. Native geometry must make no density calls.
            empty_override={'model:RFG-NucRemovalE@Pdg=1000180400':2.}
            empty_row=[1000180400,11,0,1.,-2,0,0,identity['maximum_nodes_per_profile_order']]
            with slot('empty shifted-support no-density regression'):
                empty=native('Default',[empty_row],empty_override)
            validate_header(fixtures[0],*empty,empty_override)
            e=empty[1]
            assert e['q0_lower']>e['q0_upper'] and len(e['outer_edges'])==1
            assert e['panel_nodes']==[] and e['total_panels']==e['planned_total_nodes']==e['selected_nodes']==e['calls']==e['value']==e['guard_measure']==0
            atomic_json(out/'empty-domain-regression.json',dict(passed=True,request=empty_row,overrides=empty_override,raw=empty))
            reports=[]
            for case in fixtures:
                rules=[observe(case,order,{},f"{case['name']}-nominal-{order}",preflight_only=args.phase=='preflight') for order in identity['orders']]
                if args.phase=='preflight':reports.extend(rules);continue
                value=read(pilot/'pure-8.json')['value'];coarse,fine=rules
                rv=abs(coarse['value']-fine['value'])/abs(fine['value']);nv=abs(value-fine['value'])/abs(value)
                r=dict(passed=bool(max(rv,nv)<identity['value_gate']),name=case['name'],value=value,native_value=fine['value'],native_relative=nv,native_refinement=rv,nodes=[x['nodes'] for x in rules]);atomic_json(out/(case['name']+'-comparison.json'),r);assert r['passed'],r;reports.append(r)
            atomic_json(out/(args.phase+'-summary.json'),dict(passed=True,profiles=reports,native_new=native.calls,native_reused=native.cached))
        else:
            assert read(out/'pilot-summary.json')['passed'];checks=[]
            for case in fixtures:
                keys=case['keys'];p=case['parameters'];fine=read(pilot/'pure-8.json');scales=np.maximum(abs(np.array([p[k] for k in keys])),.01)
                base={override_key(k):v for k,v in p.items()}
                for col,key in enumerate(keys):
                    for fraction in identity['fractions']:
                        step=float(scales[col]*fraction);pair=[]
                        for sign in (-1,1):
                            perturb=base|{override_key(key):p[key]+sign*step}
                            pair.append(observe(case,4,perturb,f"{case['name']}-fd-{col:02}-{fraction:.0e}-{sign}")['value'])
                        fd=(pair[1]-pair[0])/(2*step);error=abs(fd-fine['jacobian'][col])*scales[col]/abs(fine['value'])
                        record=dict(passed=bool(error<identity['fd_gate']),name=case['name'],key=key,fraction=fraction,step=step,native=fd,pure=fine['jacobian'][col],scaled_error=float(error),activity='locally inactive E<Q3Max' if key=='NSV-Q3Max' else 'active selected XML consumer')
                        atomic_json(out/f"{case['name']}-check-{col:02}-{fraction:.0e}.json",record);assert record['passed'],record;checks.append(record);print('Full/default-domain native XML check',record,flush=True)
            atomic_json(out/'fd-summary.json',dict(passed=True,checks=len(checks),coordinate_occurrences=len(checks)//2,max_scaled_error=max(r['scaled_error'] for r in checks),native_new=native.calls,native_reused=native.cached))
        verify(files);verify(identity['input_files'])
    except Exception as exc:
        atomic_json(out/(args.phase+'-failure.json'),dict(passed=False,exception=type(exc).__name__,message=str(exc),phase=args.phase,next_action='Preserve completed source-bound native chunks and the original full/default geometry. No automatic cap/order escalation.'));raise

if __name__=='__main__':main()
