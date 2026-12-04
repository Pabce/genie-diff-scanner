"""Selected massive P33 regular totals: all36 controls, unchanged equations."""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import maid_integrals as m,maid_xsec as point
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
from maid_density_profile import manifest,resolved
from validate_maid_integral_flavors import ROOT,GENIE,SOURCES
BASE=ROOT/'audit/full-port-execution-2026-10-31/maid'


def total_function(meta,rows,native_rows,entries,orders):
    constants=point.Constants(*(meta[k] for k in ('alpha','proton_mass','neutron_mass','photon_test','small_number','q2_min')));options=point.Options(**meta['options'])
    def evaluate(vector):
        p={k:jnp.asarray(v,dtype=vector.dtype) for k,v in meta['parameters'].items()};res=jnp.asarray(meta['resonances']['P33(1232)']['parameters'],dtype=vector.dtype)
        hp={side:{k:jnp.asarray(v,dtype=vector.dtype) for k,v in meta[side]['parameters'].items()} for side in ('proton','neutron')}
        for item,value in zip(entries,vector):
            if item['kind']=='model':p[item['name']]=value
            elif item['kind']=='resonance':res=res.at[item['index']].set(value)
            else:hp[item['side']][item['name']]=value
        values=[]
        for row,native_row in zip(rows,native_rows):
            hit,probe,name,e=row;side='proton' if hit==2212 else 'neutron';provider=meta[side];item=meta['resonances'][name]
            result=m.regular_total(p,point.ResonanceParameters(*res),hp[side],e,resonance=name,orbital=item['orbital'],hit=hit,probe=probe,
                lepton_mass=native_row['lepton_mass'],constants=constants,options=options,selected=item['selected'],apply_width_scale=provider['apply_width_scale'],
                apply_p33_width_scale=provider['apply_p33_width_scale'],w_order=orders[0],q_order=orders[1])
            values.append(result.value)
        return jnp.stack(values)
    return evaluate


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    pilot=BASE/'integral-flavor-pilot-v1';progress=json.loads((pilot/'progress.json').read_text());assert {0,1}.issubset({c['index'] for c in progress['cases']})
    guard=BASE/'integral-pseudothreshold-guard-v1';bridge=json.loads((guard/'result.json').read_text());assert bridge['state']=='passed_guard_only_source_native_and_test_bridge'
    assert bridge['model_sha256']==sha(ROOT/'src/genie_diff_scanner/models/maid_integrals.py') and bridge['reference_sha256']==sha(ROOT/'reference/maid_integrals.cxx')
    prior=guard/'native'
    identity=json.loads((prior/'identity.json').read_text());paths=[Path(p) for p in identity['files'] if p!=str(ROOT/'out/reference/maid_integrals')]
    native=DirectCampaign(out,ROOT/'out/reference/maid_integrals',paths,genie=GENIE,tune='G21_11m_00_000',native_profile=identity['native_profile']);assert native.identity==identity
    source={p:sha(ROOT/p) for p in SOURCES};source['scripts/qualify_maid_flavor_integrals.py']=sha(Path(__file__));source['scripts/maid_density_profile.py']=sha(ROOT/'scripts/maid_density_profile.py')
    rows=[[2212,13,'P33(1232)',4.],[2112,-15,'P33(1232)',12.]];orders=((20,32),(32,48));gates=dict(value=3e-11,value_refinement=2e-6,gradient_refinement=2e-5,native_fd=2e-5);fractions=(2.5e-5,6.25e-6)
    signature=digest(dict(source=source,native=native.identity_hash,rows=rows,orders=orders,gates=gates,fractions=fractions));path=out/'progress.json';saved=json.loads(path.read_text()) if path.exists() else dict(signature=signature,rules={},checks=[]);assert saved['signature']==signature
    native_rules={}
    for order in orders:
        data=[]
        for row in rows:
            with heavy('MAID P33 total nominal native '+str(order)):record=native('Default',[row+[0,*order]])
            if not data:data=[record[0]]
            else:assert data[0]==record[0]
            data.append(record[1])
        native_rules[order]=data
    meta=data[0];all_entries=manifest(meta)
    entries=[v for v in all_entries if v['kind']=='model' or v['kind']=='provider' or (v['kind']=='resonance' and v['resonance']=='P33(1232)')];assert len(entries)==36
    inactive=[v for v in all_entries if v not in entries];assert len(inactive)==392
    theta=jnp.asarray([v['nominal'] for v in entries],dtype=jnp.float64)
    atomic_json(out/'fixture.json',dict(rows=rows,native_fine=native_rules[orders[1]],manifest=entries,source_inactive_selected_P33_coordinates=inactive,source_hashes=source))
    for order in orders:
        key=str(order);record=saved['rules'].setdefault(key,dict(AD_blocks=[]));data=native_rules[order];expected=np.asarray([v['value'] for v in data[1:]]);fn=total_function(meta,rows,data[1:],entries,order)
        if 'value' not in record:
            with heavy('MAID P33 total pure value '+key):value=np.asarray(jax.jit(fn)(theta))
            err=float(np.max(abs(value-expected)/np.maximum(abs(expected),1e-18)));assert err<gates['value'],err
            record.update(value=value.tolist(),native=expected.tolist(),native_scaled=err);atomic_json(path,saved)
        batch=6;tangent_fn=jax.jit(lambda vector,tangents:jax.vmap(lambda d:jax.jvp(fn,(vector,),(d,))[1])(tangents))
        for start in range(0,len(entries),batch):
            if any(b['start']==start for b in record['AD_blocks']):continue
            stop=min(start+batch,len(entries));directions=np.zeros((batch,len(entries)));directions[np.arange(stop-start),np.arange(start,stop)]=1
            with heavy('MAID P33 integral JVP '+key+' '+str(start)):
                jac=np.asarray(tangent_fn(theta,jnp.asarray(directions)))[:stop-start].T;assert np.isfinite(jac).all()
            record['AD_blocks'].append(dict(start=start,stop=stop,jacobian=jac.tolist()));atomic_json(path,saved);print('P33 total JVP saved',order,stop,'/36',flush=True)
        jax.clear_caches()
    coarse,fine=(saved['rules'][str(order)] for order in orders);jac=lambda rec:np.concatenate([np.asarray(b['jacobian']) for b in sorted(rec['AD_blocks'],key=lambda b:b['start'])],axis=1)
    jc,jf=jac(coarse),jac(fine);values=np.asarray(fine['value']);scales=np.maximum(abs(values),1e-18);parameter_scales=np.maximum(abs(np.asarray(theta)),1e-4)
    vr=float(np.max(abs(np.asarray(coarse['value'])-values)/scales));gr=float(np.max(abs(jc-jf)*parameter_scales[None,:]/scales[:,None]));assert vr<gates['value_refinement'] and gr<gates['gradient_refinement'],(vr,gr)
    atomic_json(out/'refinement.json',dict(value_scaled=vr,all36_gradient_scaled=gr))
    for col,item in enumerate(entries):
        if any(c['key']==item['key'] for c in saved['checks']):continue
        checks=[];parameter=float(theta[col])
        with heavy('MAID P33 native total two-step XML '+item['key']):
            for fraction in fractions:
                step=fraction*parameter_scales[col];pair=[]
                for sign in (-1,1):
                    data=native('Default',[row+[0,*orders[1]] for row in rows],{item['key']:parameter+sign*step});assert resolved(data[0],item)==parameter+sign*step
                    assert all(v['assume_free'] and v['actual_a']==1 and v['status']==0 for v in data[1:]);pair.append(np.asarray([v['value'] for v in data[1:]]))
                fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jf[:,col])*parameter_scales[col]/scales));check=dict(step=float(step),native_fd=fd.tolist(),scaled_error=error)
                atomic_json(out/'latest-fd.json',dict(key=item['key'],check=check));assert np.isfinite(error) and error<gates['native_fd'],(item['key'],error);checks.append(check)
        saved['checks'].append(dict(key=item['key'],steps=checks));atomic_json(path,saved);print('P33 total native XML saved',len(saved['checks']),'/36',item['key'],flush=True)
    atomic_json(out/'summary.json',dict(state='passed_massive_P33_regular_total_all36_read_XML_coordinates',source_hashes=source,native_identity_hash=native.identity_hash,rows=rows,orders=orders,gates=gates,refinement=dict(value=vr,gradient=gr),checked_coordinates=36,source_inactive_coordinates=392,maximum_scaled_fd=max(s['scaled_error'] for c in saved['checks'] for s in c['steps']),scope='Default regular fresh P33 mu−/p E4 and tau+/n E12 totals only; all 36 read controls, source-inactive remaining392. Native owning-geometry adaptive validation is separate pilot evidence. No cached total or other-resonance/selector XML promotion.'))
if __name__=='__main__':main()
