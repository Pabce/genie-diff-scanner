#!/usr/bin/env python3
"""Bounded fresh-process SuSAv2 MEC checks with atomic native checkpoints.

Run after sourcing setup_m5.sh and explicitly unsetting GXMLPATH. External
assets remain external; the single-token weak diagnostic copy is regenerated
and identified separately from the nominal runtime whose loader fails.
"""
import argparse
import copy
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from genie_diff_scanner.models import mec_general as m
from genie_diff_scanner.models.nuclear_general import load_fermi_table
from genie_diff_scanner.inventory.native import atomic_json, validate_native_environment, verify_nominal_xml_precedence

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path('/Users/pbarham/opt/genie-dev')
ASSETS=GENIE/'data/evgen/hadron_tensors/crpa_susav2'
BASE=ROOT/'audit/full-port-execution-2026-10-31/mec-general'
PIN='b230cbdd6b35bedcd0725cd0962a9ff57d58d695'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def diagnostic_asset():
    """One explicit numerical edit; no native files are changed or redistributed."""
    source=ASSETS/'SuSAv2_1000060120_MEC_FullAll.dat'
    assert sha(source)=='c3532aa17a0488c581cff9c09bad2e23ac3b54be1f9b22edf9e1c12a493eb77f'
    old=source.read_bytes();token=b'1.32624736935e-312';assert old.count(token)==1
    new=old.replace(token,b'0.0')
    a=old.split(b'\n',3)[3].split();b=new.split(b'\n',3)[3].split()
    changed=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    assert len(a)==len(b)==804005 and changed==[2]
    assert sum(0<abs(float(t))<sys.float_info.min for t in a)==1
    directory=ROOT/'out/mec-general-assets';directory.mkdir(parents=True,exist_ok=True)
    target=directory/source.name
    if target.exists() and target.read_bytes()!=new:raise ValueError('Diagnostic asset already differs')
    target.write_bytes(new)
    em=directory/'SuSAv2_1000060120_MEC_EM.dat'
    if not em.exists():em.symlink_to(ASSETS/em.name)
    receipt=dict(profile='explicit_one_subnormal_zeroed_diagnostic_not_nominal_G21',source=str(source),source_sha256=sha(source),
        diagnostic=str(target),diagnostic_sha256=sha(target),changed_payload_indices=changed,
        original_token=token.decode(),replacement='0.0',unchanged_payload_entries=804004,
        original_double=float(token),edit_absolute_bound=1.32624736935e-312,
        supported_weak_effect_bound=0.,support_reason='Only Wxx at q0=q3=0 changes. Its bilinear support has q3<=0.005, hence guard Q2=q3^2-q0^2<=2.5e-5<1e-4 for every energy shift and multiplicative control. The fixed weak cut excludes it.')
    return target,receipt


class Campaign:
    def __init__(self,out):
        validate_native_environment(GENIE)
        if os.environ.get('GENIE_PDG_TABLE'):raise ValueError('Unexpected PDG override')
        self.out=out;self.cache=out/'native';self.cache.mkdir(parents=True,exist_ok=True)
        self.asset,self.asset_receipt=diagnostic_asset()
        atomic_json(out/'diagnostic-asset.json',self.asset_receipt)
        sourcepaths=[ROOT/'reference/mec_general.cxx',ROOT/'out/reference/mec_general']
        sourcepaths += [GENIE/'src'/s for s in ['Physics/Multinucleon/XSection/SuSAv2MECPXSec.cxx','Physics/Multinucleon/XSection/MECUtils.cxx','Physics/HadronTensors/TabulatedLabFrameHadronTensor.cxx','Physics/HadronTensors/TabulatedHadronTensorModelI.cxx','Physics/NuclearState/FermiMomentumTable.cxx','Physics/NuclearState/FermiMomentumTablePool.cxx','Physics/Common/QvalueShifter.cxx','Physics/Multinucleon/XSection/MECScaleVsW.cxx']]
        names=['CommonParam.xml','SuSAv2MECPXSec.xml','SuSAv2MECHadronTensorModel.xml','MECScaleVsW.xml','QvalueShifter.xml','FermiMomentumTables.xml','CommonParamList.xml','TuneGeneratorList.xml','MECXSec.xml']
        sourcepaths += [p for name in names for p in (GENIE/'config').rglob(name)]
        sourcepaths += [GENIE/'data/evgen/catalogues/pdg/genie_pdg_table.txt',ASSETS/'SuSAv2_1000060120_MEC_EM.dat',ASSETS/'SuSAv2_1000060120_MEC_FullAll.dat',self.asset]
        sourcepaths += list((GENIE/'lib').glob('*.dylib'))
        identity=dict(genie_commit=subprocess.check_output(['git','-C',str(GENIE),'rev-parse','HEAD'],text=True).strip(),files={str(p):sha(p) for p in sourcepaths if p.exists()},
            native_environment={k:os.environ.get(k) for k in ('GENIE','ROOTSYS','DYLD_LIBRARY_PATH','GXMLPATH')},asset_profile=self.asset_receipt['profile'])
        assert identity['genie_commit']==PIN
        ip=out/'identity.json'
        if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Native identity changed; use new versioned output')
        atomic_json(ip,identity);self.identity=digest(identity);self.calls=0;self.reused=0;self.loaded_verified={}

    def native(self,rows,overrides=(),kf=None):
        request=json.loads(json.dumps(dict(identity=self.identity,rows=rows,overrides=list(overrides),kf=kf or {})))
        key=digest(request);d=self.cache/key;receipt=d/'receipt.json'
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            assert saved['request']==request and sha(d/'native.jsonl.gz')==saved['output_sha256']
            for p,h in saved['loaded_image_hashes'].items():
                stat=Path(p).stat();stamp=(stat.st_mtime_ns,stat.st_size)
                if self.loaded_verified.get(p)!=(h,stamp):
                    assert sha(p)==h;self.loaded_verified[p]=(h,stamp)
            self.reused+=1
            return [json.loads(s) for s in gzip.decompress((d/'native.jsonl.gz').read_bytes()).decode().splitlines()]
        d.mkdir(exist_ok=True);attempt=d/('attempt-'+str(len(list(d.glob('attempt-*')))+1));attempt.mkdir()
        env=dict(os.environ)
        if kf:
            overlay=attempt/'overlay';overlay.mkdir();tree=ET.parse(GENIE/'config/FermiMomentumTables.xml')
            for key,value in kf.items():
                _,table,node=key.split('::');pdg=node.split('=')[1]
                matches=tree.findall(f"./kf_table[@name='{table}']/kf[@nucleus_pdgc='{pdg}']/p")
                assert len(matches)==1;matches[0].text=str(value)
            tree.write(overlay/'FermiMomentumTables.xml',encoding='unicode')
            env['GXMLPATH']=str(overlay)
        override_path=attempt/'overrides.tsv'
        override_path.write_text(''.join('\t'.join(map(str,r))+'\n' for r in overrides))
        inp=attempt/'points.txt';inp.write_text(''.join(' '.join(map(str,r))+'\n' for r in rows))
        raw=attempt/'native.jsonl';log=attempt/'stdout.log'
        command=[str(ROOT/'out/reference/mec_general'),str(override_path),str(inp),str(raw)]
        start=time.monotonic();print(f'MEC native {self.calls+1}: {len(rows)} points, {len(overrides)} scoped overrides',flush=True)
        with log.open('w') as stream:
            child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
            while True:
                try:code=child.wait(timeout=15);break
                except subprocess.TimeoutExpired:
                    print(f'MEC native active {time.monotonic()-start:.0f}s: {attempt}',flush=True)
                    if time.monotonic()-start>90:child.kill();child.wait();raise TimeoutError(str(attempt))
        if code:raise RuntimeError(f'Native exit{code}; preserved {attempt}')
        data=[json.loads(s) for s in raw.read_text().splitlines()]
        assert len(data)==len(rows)+2
        verify_nominal_xml_precedence(GENIE,'G21_11a_00_000',{'CommonParam.xml':data[0]['resolved_common_param']})
        archive=d/'native.jsonl.gz';archive.write_bytes(gzip.compress(raw.read_bytes(),mtime=0));raw.unlink()
        atomic_json(receipt,dict(request=request,output_sha256=sha(archive),command=command,seconds=time.monotonic()-start,
            loaded_image_hashes={p:sha(p) for p in data[0]['loaded_images'] if Path(p).is_file()},
            attempt=str(attempt.relative_to(self.out)),files={str(p.relative_to(attempt)):sha(p) for p in attempt.rglob('*') if p.is_file()}))
        self.calls+=1;return data

    def overrides(self,parameters,*,shifter=False,scaler=False,diagnostic=True):
        rows=[];kf={}
        if diagnostic:rows += [('tensor','DataPath','string',str(self.asset.parent)),('tensor','DataPathType','string','absolute')]
        if shifter:rows += [('model','QvalueShifterAlg','alg','genie::QvalueShifter/Default')]
        if scaler:rows += [('model','MECScaleAlg','alg','genie::MECScaleVsW/Default')]
        for key,value in sorted(parameters.items()):
            if key.startswith('FermiMomentumTable::'):kf[key]=float(value);continue
            consumer='scaler' if key.startswith(('MECScaleVsW','MECScleVsW')) else 'shifter' if key.startswith('QvalueShift') else 'ckm' if key=='CKM-Vud' else 'cut' if key=='EM-Q2-min' else 'model'
            if np.ndim(value):
                rows.append((consumer,'N'+key+'s','int',len(value)))
                rows += [(consumer,key+'-'+str(i),'double',float(v)) for i,v in enumerate(value)]
            else:rows.append((consumer,key,'double',float(value)))
        return rows,kf


def baseline(campaign):
    targets=[(4,2),(6,3),(12,6),(16,8),(24,12),(40,18),(56,26),(119,50),(208,82)]
    rows=[]
    for a,z in targets:
        for probe in (11,12,-12,14,-14,16,-16):
            energy=5. if abs(probe)==16 else 1.
            for q0,q3 in (((.2317,.8831),(.3513,1.0167)) if abs(probe)==16 else ((.2317,.4831),(.3513,.7167))):
                rows.append([1000000000+10000*z+10*a,probe,energy,q0,q3,0,1])
    overrides,_=campaign.overrides({})
    native=campaign.native(rows,overrides)
    table=load_fermi_table(GENIE/'config/FermiMomentumTables.xml','SuSA')
    registry=native[0]['registry'];fixtures=[];maximum=0.
    assets={em:m.load_tensor(ASSETS/'SuSAv2_1000060120_MEC_EM.dat' if em else campaign.asset,m.Profile(m.Target(12,6),11 if em else 14)).tensor for em in (False,True)}
    for i,row in enumerate(native[1:-1]):
        pdg=row['target'];target=m.Target((pdg//10)%1000,(pdg//10000)%1000)
        profile,kfs=m.profile_from_table(target,row['probe'],table)
        p={profile.scale_key:registry[profile.scale_key]['value'],m.CARBON_REMOVAL:registry[m.CARBON_REMOVAL]['value'],m.removal_key(target.a):registry[m.removal_key(target.a)]['value'],**kfs}
        p['EM-Q2-min' if profile.em else 'CKM-Vud']=native[0]['em_q2_min'] if profile.em else native[0]['ckm_registry']['CKM-Vud']['value']
        # Every active key in this direct profile is a continuous double.
        # Native JSON may spell registry doubles such as1.0 as integer tokens.
        p={key:float(value) for key,value in p.items()}
        fn=lambda pp:m.differential(assets[profile.em],profile,pp,row['energy'],row['kinetic'],row['cosine'])
        prediction=fn(p);v=float(prediction.total);ref=row['value']
        error=abs(v-ref)/max(abs(ref),1e-24);maximum=max(maximum,error)
        assert np.isfinite(v) and abs(v-ref)<=1e-24+1e-10*abs(ref),(i,v,ref,error)
        fixtures.append(dict(profile=dict(target=[target.a,target.z],probe=profile.probe,kf_target_pdg=profile.kf_target_pdg,kf_reference_pdg=profile.kf_reference_pdg),parameters=p,native=row,standalone=v,status=int(prediction.value_status[0]),gradient_status=int(prediction.gradient_status[0])))
        if (i+1)%14==0:print(f'MEC baseline comparison {i+1}/{len(rows)}; max relative {maximum:.3g}',flush=True)
    atomic_json(campaign.out/'baseline.json',dict(cases=fixtures,max_relative_error=maximum,native_profile=campaign.asset_receipt['profile']))
    return fixtures,assets


def column_check(campaign,name,fixtures,assets,*,shifter=False,scaler=False,parameter_patch=None,skip_columns=(),only_columns=()):
    table=load_fermi_table(GENIE/'config/FermiMomentumTables.xml','SuSA')
    profiles=[];parameters={};rows=[]
    for fixture in fixtures:
        row=fixture['native'];pdg=row['target'];target=m.Target((pdg//10)%1000,(pdg//10000)%1000)
        profile,_=m.profile_from_table(target,row['probe'],table,qvalue_shifter=shifter,scale_vs_w=scaler,reference_q_value=row['reference_q_value'] if shifter else None)
        profiles.append(profile);parameters.update(fixture['parameters'])
        rows.append([pdg,row['probe'],row['energy'],row['kinetic'],row['cosine'],0,0])
    parameters.update(parameter_patch or {})
    parameters={k:jnp.asarray(v,dtype=jnp.float64) for k,v in parameters.items()}
    vector,unravel=ravel_pytree(parameters)
    labels=[key+(f'[{i}]' if np.ndim(value) else '') for key,value in sorted(parameters.items()) for i in range(np.size(value))]
    def prediction(x):
        allp=unravel(x);values=[]
        for row,profile in zip(rows,profiles):
            p={key:allp[key] for key in m.parameter_keys(profile,allp)}
            values.append(m.differential(assets[profile.em],profile,p,row[2],row[3],row[4]).total)
        return jnp.stack(values)
    fn=jax.jit(prediction);jacfn=jax.jit(jax.jacfwd(prediction))
    print(f'MEC {name}: compiling {len(rows)} points × {len(vector)} live XML coordinates',flush=True)
    predicted=np.asarray(fn(vector));derivative=np.asarray(jacfn(vector))
    assert np.isfinite(predicted).all() and np.isfinite(derivative).all()
    def native(x):
        overrides,kf=campaign.overrides(unravel(x),shifter=shifter,scaler=scaler)
        data=campaign.native(rows,overrides,kf)
        return np.array([r['value'] for r in data[1:-1]])
    ref=native(vector)
    assert np.allclose(predicted,ref,rtol=1e-10,atol=1e-24),(name,predicted,ref)
    records=[];checkpoint=campaign.out/(name+'-columns.json')
    for index,label in enumerate(labels):
        if any(label.startswith(k) for k in skip_columns):continue
        if only_columns and label not in only_columns:continue
        scale=max(abs(float(vector[index])),.001);steps=[]
        for relative in ((1e-5,5e-6) if label.startswith('MECScaleVsW-WValues') else (2e-4,1e-4)):
            h=scale*relative
            plus=np.asarray(vector).copy();minus=plus.copy();plus[index]+=h;minus[index]-=h
            fd=(native(plus)-native(minus))/(2*h)
            error=np.abs((fd-derivative[:,index])*scale)/np.maximum(np.abs(ref),1e-24)
            assert np.all(error<2e-5),(name,label,error.tolist(),fd.tolist(),derivative[:,index].tolist())
            steps.append(dict(step=h,native_fd=fd.tolist(),max_scaled_error=float(error.max())))
        records.append(dict(column=label,ad=derivative[:,index].tolist(),steps=steps))
        atomic_json(checkpoint,dict(complete=len(records)==(len(only_columns) if only_columns else len(labels)),selected_columns=list(only_columns),parameters={k:np.asarray(v).tolist() for k,v in parameters.items()},points=rows,native=ref.tolist(),standalone=predicted.tolist(),records=records,
                                  acceptance='abs((AD-FD)*parameter_scale)/max(abs(native_value),1e-24)<2e-5 at two steps'))
        print(f'MEC {name} XML column {index+1}/{len(labels)}: {label}; max scaled FD error {max(s["max_scaled_error"] for s in steps):.3g}',flush=True)
    return records


def derivatives(campaign,fixtures,assets):
    selected=[f for f in fixtures if f['native']['probe']==11][::2]
    selected += [f for f in fixtures if f['native']['target']==1000180400 and f['native']['probe']!=11][::2]
    base=column_check(campaign,'required-xml',selected,assets)
    # Nontrivial weights make the spline construction controls observable. The
    # exact-target shift overrides the default only for Ar; C12 exercises default.
    root=ET.parse(GENIE/'config/MECScaleVsW.xml').getroot()
    default=root.find("./param_set[@name='Default']")
    curves={name:np.array([float(v) for v in default.find(f"./param[@name='{name}']").text.split(';') if v.strip()]) for name in m.SCALER_REQUIRED[1:]}
    patch={**curves,'MECScaleVsW-Default-Weight':.9,'MECScaleVsW-WValues':np.array([.94,1.10,1.3]),'MECScaleVsW-Weights':np.array([1.2,.8,1.1]),
           'MECScleVsW-LowerLimit-Weight':.7,'MECScleVsW-UpperLimit-Weight':1.3,'QvalueShiftDefault':.1,'QvalueShift@Pdg=1000180400':.15}
    selected=[copy.deepcopy(f) for f in fixtures if f['native']['target'] in (1000060120,1000180400) and f['native']['probe'] in (11,14,-14)][::2]
    # One lower-map and one upper-map point per target/probe makes both endpoint
    # weights and all global spline coefficients relevant to the fixture set.
    expanded=[]
    for f in selected:
        for q0,q3 in ((.0917,.4513),(.3513,.7167)):
            item=copy.deepcopy(f);r=item['native'];kin=r['energy']-q0-r['final_mass'];kf=np.sqrt(kin*kin+2*kin*r['final_mass'])
            r.update(kinetic=kin,cosine=(r['energy']**2+kf*kf-q3*q3)/(2*r['energy']*kf))
            expanded.append(item)
    optional=column_check(campaign,'optional-xml',expanded,assets,shifter=True,scaler=True,parameter_patch=patch)
    return len(base),len(optional)


def projections(campaign,fixtures,assets):
    from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
    records=[]
    for probe in (11,14):
        f=next(f for f in fixtures if f['native']['target']==1000180400 and f['native']['probe']==probe)
        r=f['native'];p={k:jnp.asarray(v,dtype=jnp.float64) for k,v in f['parameters'].items()}
        profile=m.Profile(m.Target(40,18),probe,kf_target_pdg=f['profile']['kf_target_pdg'],kf_reference_pdg=f['profile']['kf_reference_pdg'])
        vector,unravel=ravel_pytree(p);labels=sorted(p)
        bounds=(.2217,.2431,.4613,.4877)
        def run(order,x):
            rule=gauss_legendre(order)
            fn=jax.jit(lambda xx:m.integral_q0_q3(assets[profile.em],profile,unravel(xx),r['energy'],bounds,rule).total)
            value=float(fn(x));gradient=np.asarray(jax.jit(jax.jacfwd(fn))(x))
            return value,gradient
        print(f'MEC finite projection probe{probe}: live split rule4',flush=True)
        low=run(4,vector)
        print(f'MEC finite projection probe{probe}: live split rule6',flush=True)
        high=run(6,vector)
        # Independent native rectangular quadrature uses only fixed 0.005 panels
        # subdivided in the external guard coordinates; no JAX density callback.
        def native_integral(x,order):
            pp=unravel(x);shift=float(m.energy_shift(profile,pp))
            q0edges=sorted(set([bounds[0],bounds[1]]+[float(t)+shift for t in np.asarray(assets[profile.em].q0) if bounds[0]<float(t)+shift<bounds[1]]))
            # Include the small finite-electron tensor/guard-q3 difference by
            # refining independently; 16/24 nodes/panel establish its receipt.
            q3edges=sorted(set([bounds[2],bounds[3]]+[float(t) for t in np.asarray(assets[profile.em].q3) if bounds[2]<t<bounds[3]]))
            nodes,weights=np.polynomial.legendre.leggauss(order);rows=[]
            for a,b in zip(q0edges[:-1],q0edges[1:]):
                for c,d in zip(q3edges[:-1],q3edges[1:]):
                    for i,n0 in enumerate(nodes):
                        for j,n3 in enumerate(nodes):rows.append([r['target'],probe,r['energy'],(a+b)/2+(b-a)/2*n0,(c+d)/2+(d-c)/2*n3,weights[i]*weights[j]*(b-a)*(d-c)/4,1])
            overrides,kf=campaign.overrides(pp)
            data=campaign.native(rows,overrides,kf)
            return data[-1]['weighted_integral']
        ref1=native_integral(vector,8);ref2=native_integral(vector,12)
        assert abs(high[0]-ref2)<1e-7*abs(ref2)
        assert abs(ref1-ref2)<1e-7*abs(ref2)
        assert abs(low[0]-high[0])<1e-10*abs(high[0])
        assert np.max(np.abs((low[1]-high[1])*np.maximum(np.abs(vector),.001)))/abs(high[0])<1e-8
        fd=[]
        for index,key in enumerate(labels):
            scale=max(abs(float(vector[index])),.001);steps=[]
            for fraction in (2e-4,1e-4):
                h=scale*fraction;plus=np.asarray(vector).copy();minus=plus.copy();plus[index]+=h;minus[index]-=h
                d=(native_integral(plus,8)-native_integral(minus,8))/(2*h)
                error=abs((d-high[1][index])*scale/high[0])
                assert error<3e-4,(probe,key,error,d,high[1][index])
                steps.append(dict(step=h,native_fd=d,scaled_error=error))
            fd.append(dict(parameter=key,ad=float(high[1][index]),steps=steps))
            print(f'MEC integral probe{probe} FD {index+1}/{len(labels)}: {key}',flush=True)
        records.append(dict(probe=probe,bounds=bounds,parameters={k:float(v) for k,v in p.items()},standalone=high[0],native=ref2,
                            native_refinement_difference=abs(ref2-ref1),standalone_refinement_difference=abs(low[0]-high[0]),fd=fd,
                            measure='GeV^-2 per nucleus; finite guard(q0,q3) rectangle; not native MECXSec total'))
        atomic_json(campaign.out/'projections.json',records)
    return records


def control_shapes(campaign,fixtures,assets):
    from genie_diff_scanner.models.mec_controls import mec_scale
    base=next(f for f in fixtures if f['native']['target']==1000180400 and f['native']['probe']==11)
    row=base['native'];records=[]
    for size in (2,3,4,16):
        q3=np.linspace(.05,1.25,size);q0=.01+.2*q3*q3
        for endpoints in (False,True):
            p={**base['parameters'],'MECScaleVsW-Default-Weight':.9,
               'MECScaleVsW-LowerLimitQ3':q3,'MECScaleVsW-LowerLimitQ0':q0,
               'MECScaleVsW-WValues':np.array([]),'MECScaleVsW-Weights':np.array([])}
            if endpoints:p.update({'MECScleVsW-LowerLimit-Weight':.7,'MECScleVsW-UpperLimit-Weight':1.3})
            rows=[[row['target'],11,1.,q,r,0,1] for q,r in ((.0917,.4513),(.3513,.7167),(.0217,.2513))]
            overrides,kf=campaign.overrides(p,scaler=True)
            native=campaign.native(rows,overrides,kf)
            for point in native[1:-1]:
                result=mec_scale(p,point['q0'],point['q3'])
                assert bool(result.valid)
                np.testing.assert_allclose(float(result.value),point['optional_scale'],rtol=2e-12,atol=1e-14)
            records.append(dict(spline_knots=size,explicit_endpoint_weights=endpoints,native_scales=[p['optional_scale'] for p in native[1:-1]],passed=True))
    atomic_json(campaign.out/'optional-shapes.json',records)
    return records


def active_tail_controls(campaign,fixtures,assets):
    previous=json.loads((campaign.out/'optional-xml-columns.json').read_text())
    patch={k:v for k,v in previous['parameters'].items() if k.startswith(('MECScaleVsW','MECScleVsW','QvalueShift'))}
    selected=[]
    for f in fixtures:
        r=f['native']
        if r['target']!=1000180400 or r['probe'] not in (11,14) or r['input_x']!=.2317:continue
        for q0,q3 in ((.6513,.9167),(.3513,.4513),(.0217,.4513)):
            item=copy.deepcopy(f);r=item['native'];kin=r['energy']-q0-r['final_mass'];kf=np.sqrt(kin*kin+2*kin*r['final_mass'])
            r.update(kinetic=kin,cosine=(r['energy']**2+kf*kf-q3*q3)/(2*r['energy']*kf));selected.append(item)
    columns=('MECScaleVsW-WValues[2]','MECScaleVsW-Weights[2]','MECScleVsW-UpperLimit-Weight','MECScaleVsW-Default-Weight')
    records=column_check(campaign,'active-tail-controls',selected,assets,shifter=True,scaler=True,parameter_patch=patch,only_columns=columns)
    for record in records:assert np.max(np.abs(record['ad']))>0,record['column']
    return records


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);parser.add_argument('--derivatives',action='store_true');parser.add_argument('--projections',action='store_true');parser.add_argument('--shapes',action='store_true');parser.add_argument('--tails',action='store_true');args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('MEC waiting for shared compute lock',flush=True);time.sleep(10)
        start=time.monotonic();campaign=Campaign(args.out)
        scientific=[ROOT/p for p in ['src/genie_diff_scanner/models/mec_general.py','src/genie_diff_scanner/models/mec_controls.py','src/genie_diff_scanner/models/tensor_weak.py','src/genie_diff_scanner/numerics/cubic.py','src/genie_diff_scanner/assets/tensors.py','src/genie_diff_scanner/models/nuclear_general.py','src/genie_diff_scanner/core/contracts.py','scripts/validate_mec_general.py','reference/mec_general.cxx']]
        source_before={str(p):sha(p) for p in scientific}
        fixtures,assets=baseline(campaign)
        columns=derivatives(campaign,fixtures,assets) if args.derivatives else ()
        integrals=projections(campaign,fixtures,assets) if args.projections else ()
        shapes=control_shapes(campaign,fixtures,assets) if args.shapes else ()
        tails=active_tail_controls(campaign,fixtures,assets) if args.tails else ()
        source_after={str(p):sha(p) for p in scientific}
        assert source_before==source_after,'Scientific source changed during qualification'
        atomic_json(args.out/'summary.json',dict(source_hashes=source_after,passed=True,baseline_points=len(fixtures),column_counts=columns,projection_count=len(integrals),shape_profiles=len(shapes),active_tail_controls=len(tails),new_native=campaign.calls,reused_native=campaign.reused,seconds=time.monotonic()-start))

if __name__=='__main__':main()
