#!/usr/bin/env python3
"""Fresh-process, resumable direct Nieves MEC density/derivative qualification."""
import argparse,copy,fcntl,json,os,time
from pathlib import Path
import xml.etree.ElementTree as ET
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import mec_nieves as m

ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
ASSETS=GENIE/'data/evgen/hadron_tensors/nieves'


def make_campaign(out):
    source=[ROOT/'reference/mec_nieves.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/mec-nieves-build-command.json']
    source += [GENIE/'src'/s for s in ['Physics/Multinucleon/XSection/NievesSimoVacasMECPXSec2016.cxx','Physics/Multinucleon/XSection/MECUtils.cxx','Physics/Multinucleon/XSection/MECScaleVsW.cxx','Physics/HadronTensors/TabulatedLabFrameHadronTensor.cxx','Physics/HadronTensors/TabulatedHadronTensorModelI.cxx','Physics/HadronTensors/NievesMECHadronTensorModel.cxx','Physics/Common/QvalueShifter.cxx','Framework/Conventions/Constants.h','Framework/Interaction/Interaction.cxx','Framework/Interaction/InitialState.cxx','Framework/ParticleData/PDGLibrary.cxx','Framework/Numerical/BLI2DNonUnifObjectGrid.h']]
    source += sorted(ASSETS.glob('*.dat'))
    assert all(p.exists() for p in source)
    return DirectCampaign(out,ROOT/'out/reference/mec_nieves',source,genie=GENIE)


def overrides(parameters,*,shifter=False,scaler=False):
    result={}
    if shifter:result['model::QvalueShifterAlg']='alg:genie::QvalueShifter/Default'
    if scaler:result['model::MECScaleAlg']='alg:genie::MECScaleVsW/Default'
    for key,value in parameters.items():
        consumer='scaler' if key.startswith(('MECScaleVsW','MECScleVsW')) else 'shifter' if key.startswith('QvalueShift') else 'model'
        if np.ndim(value):
            result[consumer+'::N'+key+'s']=len(value)
            result.update({consumer+'::'+key+'-'+str(i):float(v) for i,v in enumerate(value)})
        else:result[consumer+'::'+key]=float(value)
    return result


def checked_native(native,rows,parameters=None,*,shifter=False,scaler=False):
    requested=overrides(parameters or {},shifter=shifter,scaler=scaler)
    data=native('Nieves',rows,requested)
    for name,value in requested.items():
        consumer,key=name.split('::',1)
        registry=data[0]['registry' if consumer=='model' else consumer+'_registry']
        assert key in registry,('Missing native override readback',name)
        actual=registry[key]['value']
        if isinstance(value,str) and value.startswith('alg:'):
            name,config=value[4:].split('/',1);assert actual==dict(name=name,config=config)
        elif isinstance(value,str):assert actual==value.removeprefix('string:')
        else:assert actual==value,('Native override readback mismatch',name,actual,value)
    return data


def baseline(native,out):
    rows=[]
    for a,z in [(4,2),(12,6),(16,8),(27,13),(40,18),(40,20),(56,26),(132,54),(208,82)]:
        target=1000000000+10000*z+10*a
        for current in ('CC','NC'):
            for probe in (12,-12,14,-14,16,-16):
                for channel in ('inclusive','pn','delta','delta_pn'):
                    energy=5. if abs(probe)==16 and current=='CC' else 1.
                    q3=.8831 if energy==5. else .4831
                    rows.append([target,probe,current,channel,energy,.2317,q3,0,1])
    raw=checked_native(native,rows);meta=raw[0];reg=meta['tensor_registry']
    available={int(key.split('=')[1]) for key in reg if key.startswith('MEC_FullAll@') and (ASSETS/reg[key]['value']).exists()}
    tensors={};fixtures=[];maximum=0.
    for i,r in enumerate(raw[1:]):
        target=m.Target((r['target']//10)%1000,(r['target']//10000)%1000)
        selected=m.resolve_tensor_target(target,available)
        profile=m.Profile(target,r['probe'],selected,r['target_q_value'],r['current'],r['channel'])
        cachekey=(selected,profile.channel.startswith('delta'))
        if cachekey not in tensors:
            paths={kind:ASSETS/reg['MEC_'+kind+'@Pdg='+str(selected)]['value'] for kind in ['FullAll','Fullpn','DeltaAll','Deltapn']}
            tensors[cachekey]=m.load_bundle(paths,profile)
        bundle,assets=tensors[cachekey]
        p={profile.scale_key:float(meta['registry'][profile.scale_key]['value'])}
        prediction=m.differential(bundle,profile,p,r['energy'],r['kinetic'],r['cosine']);value=float(prediction.total)
        error=abs(value-r['value'])/max(abs(r['value']),1e-24);maximum=max(maximum,error)
        assert np.isfinite(value) and abs(value-r['value'])<1e-24+1e-10*abs(r['value']),(r,value,error)
        fixtures.append(dict(native=r,profile=dict(target=[target.a,target.z],tensor_target=selected),parameters=p,standalone=value,status=int(prediction.value_status[0]),assets={k:dict(path=a.path,sha256=a.sha256) for k,a in assets.items()}))
        if (i+1)%48==0:
            print(f'Nieves baseline {i+1}/{len(rows)} points; max relative{maximum:.3g}',flush=True)
            atomic_json(out/'baseline-progress.json',dict(points=i+1,maximum_relative_error=maximum))
    atomic_json(out/'fixtures.json',dict(meta=meta,cases=fixtures,max_relative_error=maximum))
    return fixtures,tensors


def derivative_check(native,out,fixtures,tensors,*,optional=False):
    chosen=[]
    for f in fixtures:
        r=f['native']
        if r['target'] not in (1000060120,1000180400) or r['probe'] not in (14,-14):continue
        if r['channel'] not in ('inclusive','delta_pn'):continue
        chosen.append(f)
    p={'MEC-CC-XSecScale':1.,'MEC-NC-XSecScale':1.}
    if optional:
        xml=ET.parse(GENIE/'config/MECScaleVsW.xml').getroot().find("./param_set[@name='Default']")
        for key in m.SCALER_REQUIRED[1:]:p[key]=np.array([float(v) for v in xml.find(f"./param[@name='{key}']").text.split(';') if v.strip()])
        p.update({'QvalueShiftDefault':.1,'QvalueShift@Pdg=1000180400':.15,'MECScaleVsW-Default-Weight':.9,
                  'MECScaleVsW-WValues':np.array([.94,1.1,1.3]),'MECScaleVsW-Weights':np.array([1.2,.8,1.1]),
                  'MECScleVsW-LowerLimit-Weight':.7,'MECScleVsW-UpperLimit-Weight':1.3})
    parameters={k:jnp.asarray(v,dtype=jnp.float64) for k,v in p.items()};vector,unravel=ravel_pytree(parameters)
    rows=[];profiles=[];bundles=[]
    for fixture in chosen:
        r=fixture['native'];a,z=fixture['profile']['target'];profile=m.Profile(m.Target(a,z),r['probe'],fixture['profile']['tensor_target'],r['target_q_value'],r['current'],r['channel'],optional,optional)
        coordinates=[(.0917,.4513),(.3513,.4513),(.6513,.9167)] if optional else [(r['q0'],r['q3'])]
        for q0,q3 in coordinates:
            kinetic=r['energy']-q0-r['final_mass'];kf=np.sqrt(kinetic*kinetic+2*kinetic*r['final_mass']);cosine=(r['energy']**2+kf*kf-q3*q3)/(2*r['energy']*kf)
            rows.append([r['target'],r['probe'],r['current'],r['channel'],r['energy'],kinetic,cosine,0,0]);profiles.append(profile);bundles.append(tensors[(profile.tensor_target_pdg,profile.channel.startswith('delta'))][0])
    def function(x):
        allp=unravel(x)
        return jnp.stack([m.differential(bundle,profile,{k:allp[k] for k in m.parameter_keys(profile,allp)},row[4],row[5],row[6]).total for row,profile,bundle in zip(rows,profiles,bundles)])
    fn=jax.jit(function);jac=jax.jit(jax.jacfwd(function))
    name='optional' if optional else 'required';print(f'Nieves {name} AD: {len(rows)} points × {len(vector)} XML coordinates',flush=True)
    actual=np.asarray(fn(vector));ad=np.asarray(jac(vector));assert np.isfinite(ad).all()
    def reference(x):return np.array([r['value'] for r in checked_native(native,rows,unravel(x),shifter=optional,scaler=optional)[1:]])
    expected=reference(vector);np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-24)
    labels=[key+(f'[{i}]' if np.ndim(value) else '') for key,value in sorted(parameters.items()) for i in range(np.size(value))];records=[]
    for index,label in enumerate(labels):
        scale=max(abs(float(vector[index])),.001);checks=[]
        for fraction in ((1e-5,5e-6) if label.startswith('MECScaleVsW-WValues') else (2e-4,1e-4)):
            step=scale*fraction;plus=np.asarray(vector).copy();minus=plus.copy();plus[index]+=step;minus[index]-=step
            fd=(reference(plus)-reference(minus))/(2*step);error=np.abs((fd-ad[:,index])*scale)/np.maximum(abs(expected),1e-24)
            assert np.all(error<2e-5),(label,float(error.max()))
            checks.append(dict(step=step,native_fd=fd.tolist(),max_scaled_error=float(error.max())))
        records.append(dict(column=label,ad=ad[:,index].tolist(),checks=checks))
        atomic_json(out/(name+'-columns.json'),dict(complete=len(records)==len(labels),points=rows,parameters={k:np.asarray(v).tolist() for k,v in parameters.items()},native=expected.tolist(),standalone=actual.tolist(),columns=records))
        print(f'Nieves {name} XML {index+1}/{len(labels)}: {label}; max scaled error{max(c["max_scaled_error"] for c in checks):.3g}',flush=True)
    return len(records)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);parser.add_argument('--derivatives',action='store_true');args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('Nieves waiting for shared compute lock',flush=True);time.sleep(10)
        start=time.monotonic();native=make_campaign(args.out);fixtures,tensors=baseline(native,args.out)
        columns=[]
        if args.derivatives:
            columns.append(derivative_check(native,args.out,fixtures,tensors));columns.append(derivative_check(native,args.out,fixtures,tensors,optional=True))
        atomic_json(args.out/'summary.json',dict(passed=True,baseline_points=len(fixtures),column_counts=columns,new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-start,
                    source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/genie_diff_scanner/models/mec_nieves.py',ROOT/'src/genie_diff_scanner/models/tensor_valencia.py',ROOT/'src/genie_diff_scanner/models/mec_controls.py',ROOT/'src/genie_diff_scanner/models/tensor_weak.py']}))

if __name__=='__main__':main()
