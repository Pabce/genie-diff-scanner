#!/usr/bin/env python3
"""Independent adaptive native density checks for the pure full-domain pilot."""
from pathlib import Path
import argparse, time
import numpy as np
from susav2_default_domain_common import ROOT,GENIE,BASE,read,sha,verify,slot
from direct_native_campaign import DirectCampaign
from qualify_qel_susav2_xml_integrals import override_key as point_override
from genie_diff_scanner.inventory.native import atomic_json

def override_key(key):
    return 'integrator:'+key if key=='NSV-Q3Max' else point_override(key)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--phase',choices=['pilot','fd'],required=True);ap.add_argument('--pilot',type=Path,default=BASE/'pilot-v1');ap.add_argument('--out',type=Path,default=BASE/'native-v1');args=ap.parse_args()
    pilot=args.pilot.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    assert read(pilot/'summary.json')['passed'];pi=read(pilot/'processing-identity.json');verify(pi['sources'])
    fixtures=[read(pilot/(name+'-inputs.json')) for name in ('proton','neutron')]
    build=BASE/'observer-v1/build.json';bi=read(build);verify(bi['original_source']);verify(bi['bridge_source']);verify(bi['binary'])
    bridge_review=ROOT/'audit/continuous-campaign-2026-11-02/susav2-default-domain-review/observer-bridge-review.json'
    assert read(bridge_review)['passed']
    sources=pi['sources']|{str(p):sha(p) for p in [Path(__file__).resolve(),ROOT/'scripts/direct_native_campaign.py',ROOT/'scripts/qualify_qel_susav2_xml_integrals.py',ROOT/'reference/susav2_default_domain.cxx',ROOT/'reference/catalogue_json.h',build,bridge_review]}
    refs=[pilot/'summary.json',pilot/'processing-identity.json']+[pilot/f'{n}-{s}.json' for n in ('proton','neutron') for s in ('inputs','pure-4','pure-8','comparison')]
    identity=dict(sources=sources,pure_inputs={str(p):sha(p) for p in refs},native_cap=5000000,cap_fraction_gate=.8,native_tolerances=[1e-7,1e-9],native_timeout_seconds=180,value_gate=3e-6,fd_gate=3e-5,fd_fractions=[1e-3,5e-4],scope='Ar40 e− E1 default NSV-Q3Max2 full outgoing rectangle; no shifter; actual selected species independently')
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity,'Use a fresh versioned output for changed identities'
    atomic_json(ip,identity)
    old=read(ROOT/'audit/full-port-execution-2026-10-31/qel-susav2-general/point-pilot-v2/identity.json')
    files=[Path(p) for p in old['files'] if '/out/reference/' not in p]
    files += [ROOT/'reference/susav2_default_domain.cxx',ROOT/'reference/catalogue_json.h',build,GENIE/'src/Physics/Multinucleon/XSection/MECXSec.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Physics/QuasiElastic/EventGen/QELInteractionListGenerator.cxx']
    native=DirectCampaign(out,ROOT/'out/reference/susav2_default_domain',files,genie=GENIE,timeout=identity['native_timeout_seconds'],native_profile='SuSAv2_config1_actual_density_cell_split_GSL_full_default_MECXSec_rectangle;output_only_bridge_actual_species_counts;no_stochastic_Integral')
    def observed(case,tolerance,overrides,label):
        path=out/(label+'.json')
        with slot(label):
            raw=native('SuSAv2',[[1000180400,11,case['profile']['hit_pdg'],1.,tolerance,identity['native_cap']]],overrides)
        atomic_json(path,raw)
        h,v=raw
        assert h['algorithm']=='genie::SuSAv2QELPXSec' and h['config']=='SuSAv2'
        assert h['registry']['Model-Config']['value']==1 and 'QvalueShifterAlg' not in h['registry'] and 'shifter_registry' not in h
        assert h['integrator_algorithm']=='genie::MECXSec' and h['integrator_configuration']=='Default'
        for key in case['keys']:
            expected=overrides.get(override_key(key),case['parameters'][key])
            if key.startswith('FermiMomentumTable::'):
                field='kf_reference' if key.endswith('=1000060120') else 'kf_target'
                assert v[field]==expected
            else:
                registry=h['integrator_registry'] if key=='NSV-Q3Max' else h['kinematics_registry'] if key=='EM-Q2-min' and overrides else h['registry']
                if key=='EM-Q2-min' and not overrides:assert h['em_q2_min']==expected
                else:assert registry[key]['value']==expected
        expected_cut=overrides.get('cut:EM-Q2-min',.02)
        assert h['em_q2_min']==v['applied_q2_cut']==expected_cut
        assert h['optional_kinematics_added']==bool(overrides.get('cut:EM-Q2-min'))
        assert v['target_z']==18 and v['target_n']==22 and v['selected_hit_count']==2*case['multiplicity']
        assert v['optional_qshift']==0 and v['q3max']==overrides.get('integrator:NSV-Q3Max',2.)
        assert v['cosine_lower']==-1 and v['lepton_energy_lower']==v['final_mass']
        assert v['guard_energy']==1. and v['incoming_momentum']==case['domain']['incoming_momentum']
        for key in ('incident_mass','final_mass','hit_mass','recoil_mass'):assert v[key]==case['constants'][key]
        threshold=((v['recoil_mass']+v['final_mass'])**2-v['hit_mass']**2)/(2*v['hit_mass'])
        assert abs(v['native_threshold']-threshold)<1e-15 and v['above_threshold']
        report=dict(passed=bool(v['status']==0 and v['calls']==v['evaluations'] and 0<v['calls']<=identity['native_cap']*identity['cap_fraction_gate'] and np.isfinite(v['value']) and np.isfinite(v['error_estimate']) and 0<=v['error_estimate']<=tolerance*abs(v['value'])),calls=v['calls'],cap=v['cap'],headroom=1-v['calls']/v['cap'],status=v['status'],value=v['value'],estimated_error=v['error_estimate'],relative_tolerance=tolerance,raw_sha256=sha(path),raw_path=str(path))
        atomic_json(out/(label+'-validation.json'),report)
        assert report['passed'],report
        return v['value']
    try:
        if args.phase=='pilot':
            reports=[]
            for case in fixtures:
                values=[observed(case,tol,{},f"{case['name']}-nominal-{tol:.0e}") for tol in identity['native_tolerances']]
                want=read(pilot/(case['name']+'-pure-8.json'))['value']
                discrepancy=abs(values[-1]-want)/abs(want);refinement=abs(values[0]-values[1])/abs(values[1])
                report=dict(name=case['name'],passed=bool(max(discrepancy,refinement)<identity['value_gate']),native_relative=discrepancy,native_tolerance_refinement=refinement,value=want,native_value=values[-1]);atomic_json(out/(case['name']+'-comparison.json'),report);assert report['passed'],report;reports.append(report)
            atomic_json(out/'pilot-summary.json',dict(passed=True,profiles=reports,native_calls=native.calls,native_cached=native.cached))
        else:
            assert read(out/'pilot-summary.json')['passed'];checks=[]
            for case in fixtures:
                p=case['parameters'];keys=case['keys'];fine=read(pilot/(case['name']+'-pure-8.json'));scales=np.maximum(abs(np.array([p[k] for k in keys])),.01)
                base={override_key(k):v for k,v in p.items()}
                for col,key in enumerate(keys):
                    for frac in identity['fd_fractions']:
                        step=float(scales[col]*frac)
                        pair=[observed(case,1e-9,base|{override_key(key):p[key]+sign*step},f"{case['name']}-fd-{col:02}-{frac:.0e}-{sign}") for sign in (-1,1)]
                        fd=(pair[1]-pair[0])/(2*step);error=abs(fd-fine['gradient'][col])*scales[col]/abs(fine['value'])
                        r=dict(name=case['name'],key=key,fraction=frac,step=step,native=fd,pure=fine['gradient'][col],scaled_error=float(error),passed=bool(error<identity['fd_gate']),activity='locally inactive E<Q3Max' if key=='NSV-Q3Max' else 'active selected continuous XML consumer')
                        atomic_json(out/f"{case['name']}-check-{col:02}-{frac:.0e}.json",r);assert r['passed'],r;checks.append(r);print('Default-domain native XML check',r,flush=True)
            atomic_json(out/'fd-summary.json',dict(passed=True,checks=len(checks),coordinate_occurrences=len(checks)//2,max_scaled_error=max(c['scaled_error'] for c in checks),native_calls=native.calls,native_cached=native.cached))
        verify(sources);verify(identity['pure_inputs'])
    except Exception as exc:
        atomic_json(out/f'{args.phase}-failure.json',dict(type=type(exc).__name__,message=str(exc),phase=args.phase,next_action='Preserve the full/default-domain profile and completed receipts; no geometry substitution or cap escalation.'))
        raise

if __name__=='__main__':main()
