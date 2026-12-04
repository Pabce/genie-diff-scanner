#!/usr/bin/env python3
"""Fresh-process physical RESXSec parent pilot, with explicit shared bindings."""
import argparse,json
from pathlib import Path
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path('/Users/pbarham/opt/genie-dev')


def campaign(out):
    files=[ROOT/'reference/res_linear.cxx',ROOT/'reference/catalogue_json.h',
           ROOT/'out/reference/res-linear-build-command.json']
    names=('ReinSehgalRESPXSec','BergerSehgalRESPXSec2014','BSKLNBaseRESPXSec2014',
           'ReinSehgalRESXSecFast','RSHelicityAmplModelCC','RSHelicityAmplModelNCp',
           'RSHelicityAmplModelNCn','RSHelicityAmpl','FKR')
    for name in names:files.extend((GENIE/'src/Physics/Resonance/XSection').glob(name+'.*'))
    files += [GENIE/'src'/p for p in (
        'Physics/Common/XSecLinearCombinations.cxx','Physics/Common/XSecLinearCombinations.h',
        'Framework/Conventions/Constants.h','Framework/Conventions/Controls.h',
        'Framework/Utils/BWFunc.cxx','Framework/Utils/KineUtils.cxx',
        'Framework/ParticleData/BaryonResUtils.cxx','Framework/Interaction/KPhaseSpace.cxx',
        'Framework/EventGen/XSecAlgorithmI.cxx','Framework/Algorithm/Algorithm.cxx',
        'Framework/Algorithm/AlgConfigPool.cxx','Framework/Utils/XmlParserUtils.cxx',
        'Framework/Utils/TuneId.cxx')]
    return DirectCampaign(out,ROOT/'out/reference/res_linear',files,genie=GENIE,
        native_profile='actual_RESXSec_parent;ordered_RS_BRS_NoPauliBlock;free_hit;shared_three_widths;fresh_BWNorm_cache_primed_with_identical_widths;no_Integral')


def parameters(header,current):
    """Build all active leaves from actual registries, never infer equality."""
    from genie_diff_scanner.models import res_linear as model,res_weak as rs,res_bskln as brs
    shared={k:float(header['effective_shared_widths'][k]) for k in rs.WIDTH_KEYS}
    angle={}
    if current=='NC':
        a=header['helicity_proton_registry']['WeinbergAngle']['value']
        assert a==header['helicity_neutron_registry']['WeinbergAngle']['value']
        angle={'WeinbergAngle':float(a)}
    omitted=set(shared)|set(angle)
    p=dict(coefficients=[float(header['registry'][f'LinearCoefficients-{i}']['value']) for i in range(2)],
           normalization_widths=shared,
           rs={k:float(header['rs_registry'][k]['value']) for k in rs.parameter_keys(current) if k not in omitted},
           brs={k:float(header['brs_registry'][k]['value']) for k in brs.parameter_keys(current,model.BRS_PROFILE) if k not in omitted})
    if angle:p['helicity']=angle
    reg=header['brs_registry']
    assert reg['minibooneGA']['value'] and reg['minibooneGV']['value']
    assert not reg['GASaritaSchwinger']['value'] and not reg['GVSaritaSchwinger']['value']
    return p


def constants(header):
    from genie_diff_scanner.models import res_weak as rs
    return rs.Constants(**header['constants'],masses=tuple(r['mass'] for r in header['resonances']),
                        widths=tuple(r['width'] for r in header['resonances']))


def check_overrides(header,overrides):
    for name,value in overrides.items():
        side,key=name.split(':')
        if side=='shared':
            assert header['effective_shared_widths'][key]==value
            assert all(header[s+'_registry'][key]['value']==value for s in ('rs','brs'))
        elif side=='helicity':
            assert all(header['helicity_'+s+'_registry'][key]['value']==value for s in ('proton','neutron'))
        else:assert header['registry' if side=='parent' else side+'_registry'][key]['value']==value


def predict(header,rows):
    import jax.numpy as jnp
    import numpy as np
    from genie_diff_scanner.models import res_linear as model,res_weak as rs
    c=constants(header);pars={current:parameters(header,current) for current in ('CC','NC')}
    counts=rs.normalization_counts(model.child_parameters(pars['CC'],current='CC')[0],c)
    actual=np.empty(len(rows));status=np.empty(len(rows),dtype=int)
    groups=sorted(set(tuple(r[:4]) for r in rows))
    for res,cc,hit,probe in groups:
        indices=[i for i,r in enumerate(rows) if tuple(r[:4])==(res,cc,hit,probe)]
        e,w,q=(jnp.asarray([rows[i][k] for i in indices],dtype=jnp.float64) for k in (4,5,6))
        current='NC' if cc else 'CC'
        v=model.density(pars[current],e,w,q,current=current,probe=probe,hit=hit,resonance=res,
                        counts=counts,constants=c,normalise=header['registry']['Normalise']['value'])
        actual[indices]=np.asarray(v.total);status[indices]=np.asarray(v.value_status[0])
    return actual,status,pars,counts


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'scripts/direct_native_campaign.py',ROOT/'scripts/validate_coherent_ar_dependencies.py']
    files += [ROOT/'src/genie_diff_scanner'/p for p in ('models/res_linear.py','models/res_weak.py','models/res_bskln.py',
        'models/res_em.py','models/res_weak_helicity.py','models/free_weak.py','models/native_dispatch.py',
        'core/contracts.py','numerics/cubic.py')]
    profile=dict(sources={str(p):sha(p) for p in files},value_relative_gate=3e-10,absolute_floor=1e-28,
        scope='actual free signed-muon CC/NC physical parent WQ2 densities; shared normalization widths and NC angle only; no gradient/total/tune qualification')
    identity=out/'processing-identity.json'
    if identity.exists():assert json.loads(identity.read_text())==profile
    atomic_json(identity,profile)
    with Slot():
        import jax
        jax.config.update('jax_enable_x64',True)
        import numpy as np
        native=campaign(out)
    cases=[('nominal',{}),('normalised',{'parent:Normalise':1,'parent:LinearCoefficients-0':.7,'parent:LinearCoefficients-1':1.3}),
           ('distinct',{'rs:RES-Ma':1.19,'brs:RES-Ma':1.08,'rs:Wcut':1.45,'brs:Wcut':1.8,
                        'helicity:WeinbergAngle':.51,'parent:LinearCoefficients-0':-.2,'parent:LinearCoefficients-1':1.1}),
           ('zero_weight',{'parent:LinearCoefficients-0':0.,'parent:LinearCoefficients-1':1.})]
    records=[]
    for name,overrides in cases:
        path=out/(name+'.json')
        resonances=range(18) if name=='nominal' else (0,1,8,15)
        rows=[[r,cc,hit,probe,5.,w,q,0] for r in resonances for cc,hit,probe in ((0,2112,14),(0,2212,-14),(1,2212,14),(1,2112,-14)) for w,q in ((1.23,.2),(1.55,.55))]
        rows += [[0,0,2112,14,.01,1.23,.2,0],[0,1,2212,-14,5.,1.23,20.,0]]
        with Slot():
            raw=native('RESXSec',rows,overrides);header=raw[0];check_overrides(header,overrides)
            assert header['algorithm']=='genie::XSecLinearCombinations' and header['config']=='RESXSec'
            if path.exists():
                record=json.loads(path.read_text());assert record['rows']==rows and record['header']==header and record['native_rows']==raw[1:]
                assert record['passed'];records.append(record);print('RES physical parent saved values reused',name,flush=True);continue
            print('RES physical parent pure values',name,len(rows),flush=True)
            actual,status,pars,counts=predict(header,rows)
            want=np.asarray([r['value'] for r in raw[1:]]);children=np.asarray([r['children'] for r in raw[1:]])
            weights=np.asarray(pars['CC']['coefficients']);weights=weights/float(sum(weights)) if header['registry']['Normalise']['value'] else weights
            recomposed=weights[0]*children[:,0]+weights[1]*children[:,1]
            scale=np.maximum(abs(want),profile['absolute_floor']);error=float(np.max(abs(actual-want)/scale))
            recomposition=float(np.max(abs(recomposed-want)/scale))
            passed=bool(np.all(np.isfinite(actual)) and np.all(status<=1) and error<profile['value_relative_gate'] and recomposition<3e-15)
            record=dict(passed=passed,profile=name,overrides=overrides,rows=rows,header=header,native_rows=raw[1:],
                        parameters=pars,counts=counts,pure=actual.tolist(),value_status=status.tolist(),max_scaled_value=error,
                        max_parent_recomposition=recomposition,native_zero_count=int(np.sum(want==0)))
            atomic_json(path,record);records.append(record);print('RES parent value comparison',name,error,recomposition,passed,flush=True)
            assert passed,(name,error,recomposition)
    assert profile['sources']=={str(p):sha(p) for p in files}
    atomic_json(out/'summary.json',dict(passed=True,scope=profile['scope'],profiles=len(records),rows=sum(len(r['rows']) for r in records),
        max_scaled_value=max(r['max_scaled_value'] for r in records),max_parent_recomposition=max(r['max_parent_recomposition'] for r in records),
        native_identity=native.identity_hash,processing_identity=sha(identity),native_calls=native.calls,native_cached=native.cached,
        sources=profile['sources'],gradient_qualification=False,total_qualification=False))
    print('RES actual physical-parent pilot passed',flush=True)

if __name__=='__main__':main()
