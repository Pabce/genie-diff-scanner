#!/usr/bin/env python3
"""Pure-first bounded default-domain Ar40 EM p/n refinement; no native calls."""
from pathlib import Path
import argparse,gzip,json,time,signal
from susav2_default_domain_common import ROOT,GENIE,BASE,read,sha,verify,slot,source_identity,function
from genie_diff_scanner.inventory.native import atomic_json

def fixtures(out):
    old=ROOT/'audit/full-port-execution-2026-10-31/qel-susav2-general/point-pilot-v2'
    identity=read(old/'identity.json'); verify(identity['files']);verify(identity['configuration_namespace']['files'])
    nominal=read(old/'named-native.json');matching=[]
    for receipt in (old/'cache').glob('*.json'):
        r=read(receipt);archive=receipt.with_suffix('.json.gz')
        if r['request']['overrides']=={} and archive.is_file() and sha(archive)==r['output_sha256']:
            if json.loads(gzip.decompress(archive.read_bytes()))==nominal:
                matching.append(receipt);verify(r['loaded_image_hashes'])
    assert len(matching)==1,'Unique source-bound saved nominal native vector required'
    header=nominal[0];assert header['config']=='SuSAv2' and header['registry']['Model-Config']['value']==1
    assert 'QvalueShifterAlg' not in header['registry']
    assert header['integrator_registry']['NSV-Q3Max']['value']==2
    pdg=GENIE/'data/evgen/catalogues/pdg/genie_pdg_table.txt'
    masses={}
    for line in pdg.read_text().splitlines():
        parts=line.split()
        if len(parts)>8 and parts[1] in ('proton','neutron'):
            masses[int(parts[2])]=float(parts[7])
    cases=[]
    saved=read(old/'named.json')['cases']
    for name,hit in [('proton',2212),('neutron',2112)]:
        records=[c for c in saved if c['row'][:3]==[1000180400,11,hit]]
        assert records and all(c['parameters']==records[0]['parameters'] for c in records)
        p=records[0]['parameters']|{'NSV-Q3Max':2.}
        kind='QE_EM_'+name
        path=GENIE/'data/evgen/hadron_tensors/crpa_susav2'/header['tensor_registry'][kind+'@Pdg=1000060120']['value']
        assert sha(path)==records[0]['asset_sha256']
        incident=nominal[1]['incident_mass']; final=nominal[1]['final_mass']
        fixture=dict(name=name,energy=1.,profile=dict(target_pdg=1000180400,probe_pdg=11,hit_pdg=hit,model_config=1,table_name='SuSA',kf_target_pdg=1000200400,kf_reference_pdg=1000060120,qvalue_shifter=False),
            keys=sorted(p),parameters=p,asset=dict(path=str(path),sha256=sha(path),policy='g21_verified_zero_tail'),
            constants=dict(incident_mass=incident,final_mass=final,hit_mass=masses[hit],recoil_mass=masses[hit],alpha=header['alpha'],fermi_constant=header['gf']),
            domain=dict(kinetic_lower=0.,kinetic_upper=1-final,cosine_lower=-1.,cosine_upper=1.,nsv_q3max=2.,nsv_locally_inactive=True,incoming_momentum=(1-incident**2)**.5,guard_energy=1.),
            em_cut_identity='native fallback .02 GeV^2; derivative campaign explicitly inserts optional CommonParam/Kinematics',
            multiplicity=9 if hit==2212 else 11,
            provenance={str(q):sha(q) for q in [old/'identity.json',old/'named-native.json',old/'named.json',matching[0],matching[0].with_suffix('.json.gz'),pdg]})
        atomic_json(out/(name+'-inputs.json'),fixture);cases.append(fixture)
    return cases

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=BASE/'pilot-v1');ap.add_argument('--only',choices=['proton','neutron']);args=ap.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    identity=dict(sources=source_identity(),orders=[4,8],value_gate=3e-6,gradient_gate=3e-6,energy=1.,q3max=2.,qvalue_shifter=False)
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity,'Use a fresh versioned output for changed sources/settings'
    atomic_json(ip,identity);cases=fixtures(out)
    for case in cases:
        if args.only and case['name']!=args.only:continue
        import numpy as np
        results=[]
        for order in identity['orders']:
            path=out/f"{case['name']}-pure-{order}.json"
            if path.exists():
                result=read(path);assert result['fixture_sha256']==sha(out/(case['name']+'-inputs.json'))
            else:
                with slot(f"{case['name']} pure order{order}"):
                    def timed_out(*_):
                        atomic_json(out/'failure.json',dict(phase='pure-cost-cap',profile=case['name'],order=order,cap_seconds=240,next_action='Preserve full/default domain; no native calls.'))
                        raise TimeoutError('Bounded pure unit exceeded 240 seconds')
                    signal.signal(signal.SIGALRM,timed_out);signal.alarm(240)
                    import jax
                    jax.config.update('jax_enable_x64',True)
                    fn,x=function(case,order)
                    scalar=lambda v:fn(v).total
                    start=time.monotonic();value,gradient=jax.jit(lambda v:(scalar(v),jax.jacfwd(scalar)(v)))(x)
                    gradient=np.asarray(gradient);value=float(value)
                    assert np.isfinite(value) and np.isfinite(gradient).all()
                    prediction=jax.jit(fn)(x)
                    result=dict(value=value,gradient=gradient.tolist(),value_status=np.asarray(prediction.value_status).tolist(),gradient_status=np.asarray(prediction.gradient_status).tolist(),seconds=time.monotonic()-start,fixture_sha256=sha(out/(case['name']+'-inputs.json')))
                    atomic_json(path,result);jax.clear_caches()
                    signal.alarm(0)
                    print('SuSAv2 full/default-domain pure checkpoint',case['name'],order,result,flush=True)
            results.append(result)
        coarse,fine=results;value=fine['value'];scales=np.maximum(abs(np.array([case['parameters'][k] for k in case['keys']])),.01)
        rv=abs(coarse['value']-value)/abs(value);rg=float(np.max(abs(np.array(coarse['gradient'])-fine['gradient'])*scales/abs(value)))
        report=dict(passed=bool(rv<identity['value_gate'] and rg<identity['gradient_gate']),value_refinement=rv,gradient_refinement=rg,value=value,keys=case['keys'],nsv_gradient=fine['gradient'][case['keys'].index('NSV-Q3Max')])
        atomic_json(out/(case['name']+'-comparison.json'),report);print('SuSAv2 default-domain pure refinement',case['name'],report,flush=True)
        if not report['passed']:
            atomic_json(out/'failure.json',dict(phase='pure4to8',profile=case['name'],report=report,next_action='No native calls; preserve full/default domain and report bounded failure.'))
            raise RuntimeError('Full/default-domain pure pilot failed; native work forbidden')
    verify(identity['sources'])
    if all((out/(c['name']+'-comparison.json')).exists() for c in cases):
        atomic_json(out/'summary.json',dict(passed=True,profiles=[read(out/(c['name']+'-comparison.json')) for c in cases],scope='Ar40 E1 full default MECXSec rectangle, separate EM p/n, pure refinement only; native and isolated checks pending.'))

if __name__=='__main__':main()
