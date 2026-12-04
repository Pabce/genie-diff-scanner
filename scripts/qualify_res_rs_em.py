"""Bounded all-read-XML checks for literal named RS electromagnetic density."""
import argparse,json,math
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_rs_em as m,res_weak,res_em
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
from validate_res_rs_em import ROOT,GENIE,inputs,SOURCES
BASE=ROOT/'audit/full-port-execution-2026-10-31/maid'


def mesh(parameters,c,counts):
    mean=(c.proton_mass+c.neutron_mass)/2
    return [(count,tuple(math.floor((cut-.001)/(mass+parameters[res_weak.WIDTH_KEYS[ir]]*width-.001)*(count-1)) for cut in (mean-c.neutral_pion_mass,mean+c.neutral_pion_mass))) for mass,width,ir,count in zip(c.masses,c.widths,res_em.INDEX,counts)]


def function(meta,rows,native_rows):
    _,c,counts=inputs(meta);groups=[]
    for hit in (2212,2112):
        for index in range(18):
            ix=[i for i,row in enumerate(rows) if row[:3]==[index,hit,11]]
            if not ix:continue
            ml={native_rows[i]['lepton_mass'] for i in ix};assert len(ml)==1
            groups.append((index,hit,ix,ml.pop()))
    def evaluate(vector):
        p=dict(zip(m.PARAMETERS,vector));result=jnp.zeros(len(rows),dtype=vector.dtype)
        for index,hit,ix,ml in groups:
            e,w,q=(jnp.asarray([rows[i][j] for i in ix],dtype=vector.dtype) for j in (3,4,5))
            value=m.density(p,e,w,q,hit=hit,probe=11,lepton_mass=ml,resonance=index,counts=counts,constants=c,options=m.Options(**meta['options'])).value
            result=result.at[jnp.asarray(ix)].set(value)
        return result
    return evaluate


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    pilotdir=BASE/'fallback-rs-em-pilot-v1';summary=json.loads((pilotdir/'summary.json').read_text());assert summary['state']=='passed_bounded_literal_RS_EM_value_pilot_only'
    for path,expected in summary['source_hashes'].items():assert sha(ROOT/path)==expected,path
    seed=json.loads((pilotdir/'fixture.json').read_text());rows=[r for r in seed['rows'] if r[2]==11 and r[3]==4. and r[5]>0]
    old=json.loads((pilotdir/'identity.json').read_text());binary=ROOT/'out/reference/res_rs_em';native=DirectCampaign(out,binary,[Path(p) for p in old['files'] if p!=str(binary)],genie=GENIE,tune=old['tune'],native_profile=old['native_profile']);assert native.identity_hash==summary['native_identity_hash']
    sources={p:sha(ROOT/p) for p in SOURCES+('scripts/qualify_res_rs_em.py',)};gates=dict(value=3e-11,xml_fd=2e-6);signature=digest(dict(native=native.identity_hash,sources=sources,rows=rows,gates=gates));cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,AD=[],checks=[]);assert saved['signature']==signature
    with heavy('RS EM all-XML nominal'):data=native('EM-NoPauliBlock',rows)
    meta=data[0];_,c,counts=inputs(meta);theta=jnp.asarray([meta['parameters'][k] for k in m.PARAMETERS],dtype=jnp.float64);fn=function(meta,rows,data[1:]);expected=np.asarray([r['value'] for r in data[1:]]);scales=np.maximum(abs(expected),max(np.max(abs(expected))*1e-10,1e-18))
    atomic_json(out/'fixture.json',dict(rows=rows,native=data,parameters=list(m.PARAMETERS),source_hashes=sources,scales=scales.tolist(),counts=counts))
    if 'value' not in saved:
        with heavy('RS EM all-XML pure value'):value=np.asarray(fn(theta));error=float(np.max(abs(value-expected)/scales));assert error<gates['value'],error
        saved.update(value=value.tolist(),value_scaled=error);atomic_json(cp,saved)
    tangent_fn=jax.jit(lambda v,t:jax.jvp(fn,(v,),(t,))[1])
    for col,key in enumerate(m.PARAMETERS):
        if any(item['key']==key for item in saved['AD']):continue
        with heavy('RS EM XML tangent '+key):tangent=np.asarray(tangent_fn(theta,jnp.eye(len(theta))[col]));assert np.isfinite(tangent).all(),key
        saved['AD'].append(dict(key=key,column=col,tangent=tangent.tolist()));atomic_json(cp,saved);print('RS EM XML tangent saved',len(saved['AD']),'/',len(theta),key,flush=True)
    jac=np.stack([next(item['tangent'] for item in saved['AD'] if item['key']==key) for key in m.PARAMETERS],axis=1);jax.clear_caches()
    for col,key in enumerate(m.PARAMETERS):
        if any(item['key']==key for item in saved['checks']):continue
        parameter=float(theta[col]);scale=max(abs(parameter),1e-4);fractions=(1e-6,2.5e-7) if key in res_weak.WIDTH_KEYS else (1e-4,2.5e-5);checks=[]
        with heavy('RS EM native XML '+key):
            for fraction in fractions:
                step=fraction*scale;pair=[]
                for sign in (-1,1):
                    changed=native('EM-NoPauliBlock',rows,{key:parameter+sign*step});assert changed[0]['parameters'][key]==parameter+sign*step
                    assert res_weak.normalization_counts(changed[0]['parameters'],c)==counts
                    assert mesh(changed[0]['parameters'],c,counts)==mesh(meta['parameters'],c,counts)
                    assert [r['valid_kinematics'] for r in changed[1:]]==[r['valid_kinematics'] for r in data[1:]]
                    pair.append(np.asarray([r['value'] for r in changed[1:]]))
                fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,col])*scale/scales));check=dict(step=step,scaled_error=error,native_fd=fd.tolist());atomic_json(out/'latest.json',dict(key=key,check=check));assert error<gates['xml_fd'],(key,error);checks.append(check)
        saved['checks'].append(dict(key=key,steps=checks,nonzero_ad_count=int(np.count_nonzero(jac[:,col]))));atomic_json(cp,saved);print('RS EM native XML saved',len(saved['checks']),'/',len(theta),key,flush=True)
    atomic_json(out/'summary.json',dict(state='passed_bounded_RS_EM_all_13_read_XML_columns',source_hashes=sources,native_identity_hash=native.identity_hash,points=len(rows),coordinates=len(theta),steps_per_coordinate=2,gates=gates,value_scaled=saved['value_scaled'],maximum_scaled_fd=max(s['scaled_error'] for item in saved['checks'] for s in item['steps']),local_zero_columns=[item['key'] for item in saved['checks'] if item['nonzero_ad_count']==0],scope='Named EM-NoPauliBlock, free p/n E4 electron WQ2 samples, fresh native BWNorm, fixed count and threshold-interface mesh cells. Raw gradient qualification remains external; no energy/geometry/total or C12 equivalence.'))
if __name__=='__main__':main()
