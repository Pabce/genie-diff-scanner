"""Component-first NN+NP+PP same-profile sum from retained density vectors."""
from pathlib import Path
import hashlib,json
import numpy as np
from readback_strange_kaon_reaction_integrals import rule,KEYS
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/strange-kaon-reaction-integrals'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    plan=json.loads((BASE/'source-plan.json').read_text());assert plan['complete_nonoverlapping'] and all(sha(p)==h for p,h in plan['sources'].items())
    accepted=ROOT/'audit/continuous-campaign-2026-11-02/kaon-review/acceptance.json';acceptance=json.loads(accepted.read_text());assert acceptance['state']=='accepted_bounded_full_support_projection' and acceptance['reaction']=='NN'
    manifest=ROOT/acceptance['selected_artifacts']['path'];assert sha(manifest)==acceptance['selected_artifacts']['sha256'];original=json.loads(manifest.read_text())
    for f in original['files']:
        p=ROOT/f['path'];assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256'],'Accepted NN artifact changed: '+str(p)
    components={};identities={};references={str(accepted):sha(accepted),str(manifest):sha(manifest),str(BASE/'source-plan.json'):sha(BASE/'source-plan.json')};parameters=None;constants=None;ml=None;namespace=None;runtime_files=None
    for reaction in ('NN','NP','PP'):
        if reaction=='NN':
            base=ROOT/'audit/resume-tranche-2026-11-01/strange-kaon-integrals';pure=base/'pure-pilot-v2';readback=base/'numpy-readback-v1/result.json'
        else:
            base=BASE/reaction;pure=base/'pure-v2';readback=base/'numpy-readback-v1/result.json'
        read=json.loads(readback.read_text());assert read['passed'];references[str(readback)]=sha(readback)
        fixture=json.loads((pure/'inputs.json').read_text());fixture['reaction']=reaction
        if parameters is None:parameters=fixture['parameters'];constants=fixture['constants'];ml=fixture['lepton_mass']
        else:assert parameters==fixture['parameters'] and constants==fixture['constants'] and ml==fixture['lepton_mass']
        comp=json.loads((pure/'comparison.json').read_text());assert comp['passed'] and comp['orders'][-2:]==[[16,16,32],[32,32,64]]
        rows=[]
        for order in ([16,16,32],[32,32,64]):
            datafile=pure/('rule-'+'-'.join(map(str,order))+'.npz');assert sha(datafile)==json.loads(datafile.with_suffix('.json').read_text())['sha256'];d=np.load(datafile);points,weights=rule(fixture,order)
            np.testing.assert_allclose(weights,d['weights'],rtol=3e-10,atol=np.max(weights)*2e-13);value=float(weights@d['azimuth_values']);jac=weights@d['azimuth_jacobian'];np.testing.assert_allclose(value,d['value'],rtol=3e-13);np.testing.assert_allclose(jac,d['jacobian'],rtol=3e-12)
            rows.append(dict(value=value,jacobian=jac));references[str(datafile)]=sha(datafile)
        native=base/'native-v1';runtime=json.loads((native/'runtime/identity.json').read_text());ns=runtime['configuration_namespace'];rf=runtime['files']
        if namespace is None:namespace=ns;runtime_files=rf
        else:assert namespace==ns and runtime_files==rf
        assert all(sha(p)==h for p,h in rf.items())
        np.testing.assert_array_equal(d['scales'],np.maximum(abs(np.asarray([parameters[k] for k in KEYS])),.1));scales=d['scales']
        # Regenerate the exact actual request hash from canonical coordinates.
        request=hashlib.sha256()
        for tl,tk,ct in d['points']:
            for phi in np.asarray([0.,2*np.pi/3,4*np.pi/3]):request.update(f'1000060120 14 {dict(NN=1,NP=2,PP=3)[reaction]} 2 {tl:.17g} {tk:.17g} {ct:.17g} {phi:.17g} 0\n'.encode())
        native_values={};native_parameters={}
        for meta in native.glob('*.json'):
            r=json.loads(meta.read_text())
            if not {'parameters','request_sha256','header','native_rows'}<=set(r):continue
            archive=meta.with_suffix('.npz');assert sha(archive)==r['sha256'] and r['request_sha256']==request.hexdigest();observed=np.load(archive)['density'];assert observed.shape==(len(weights),3) and np.isfinite(observed).all()
            assert all(float(r['header']['registry'][k]['value'])==r['parameters'][k] for k in KEYS)
            native_values[meta.stem]=float(weights@((2*np.pi/3)*np.sum(observed,axis=1)));native_parameters[meta.stem]=r['parameters'];references[str(meta)]=sha(meta);references[str(archive)]=sha(archive)
        assert len(native_values)==49 and all(np.isfinite(v) and v>0 for v in native_values.values()),'A retained child integral/stencil is nonpositive'
        components[reaction]=dict(coarse=rows[0],fine=rows[1],native=native_values)
        identities[reaction]=dict(parameters=native_parameters,request_sha256=request.hexdigest(),readback_sha256=sha(readback),hit_mass=fixture['hit_mass'],count='Z' if reaction=='PP' else 'N')
    assert identities['NN']['parameters']==identities['NP']['parameters']==identities['PP']['parameters']
    child_positivity=dict(retained_child_integrals=147,all_positive=True,per_reaction={reaction:dict(count=len(c['native']),minimum=min(c['native'].values()),maximum=max(c['native'].values())) for reaction,c in components.items()},measure='Contractions of retained ordinary native density vectors; not calls to the owning stochastic Integral',source_clamp='GEVGDriver::XSecSum applies TMath::Max(0.,xsec) to each child; this clamp is inactive for these 147 positive retained contractions only',owning_Integral_and_GEVGDriver_execution_qualified=False)
    total=sum(c['fine']['value'] for c in components.values());jac=sum((c['fine']['jacobian'] for c in components.values()),np.zeros(6));coarse=sum(c['coarse']['value'] for c in components.values());coarse_jac=sum((c['coarse']['jacobian'] for c in components.values()),np.zeros(6))
    vr=abs(total-coarse)/abs(total);gr=float(np.max(abs(jac-coarse_jac)*scales/abs(total)));assert vr<2e-7 and gr<3e-6
    native_sum={name:sum(c['native'][name] for c in components.values()) for name in components['NN']['native']};ve=abs(native_sum['nominal']-total)/abs(total);assert ve<2e-7;checks=[]
    for i,key in enumerate(KEYS):
        for fraction in (1e-3,2.5e-4):
            step=scales[i]*fraction;vs=[native_sum[f'xml-{i}-h{fraction:g}-m{m:+d}'] for m in (-2,-1,1,2)];fd=(vs[0]-8*vs[1]+8*vs[2]-vs[3])/(12*step);err=float(abs(fd-jac[i])*scales[i]/abs(total));assert err<3e-6;checks.append(dict(key=key,step=float(step),native_derivative=float(fd),pure_derivative=float(jac[i]),scaled_error=err))
    # Explicit additive family proof, using existing component operators only.
    # The same vector/direction/cotangent is required before any contraction.
    operator_rows=[];operator_sources={}
    for reaction in ('NN','NP','PP'):
        if reaction=='NN':
            opbase=ROOT/'audit/resume-tranche-2026-11-01/strange-kaon-integrals/isolated-v1'
            inp=opbase/'inputs.json';artifact=opbase/'operators.npz';op=np.load(artifact)
            directfile=ROOT/'audit/resume-tranche-2026-11-01/strange-kaon-integrals/isolated-v3/ordinary-direct.npz'
            row=dict(direct=np.load(directfile)['value'],jit=op['value'],jacobian=op['jacobian'],jvp=op['jvp'],vjp=op['vjp'],direction=op['direction'],cotangent=op['cotangent'])
            payloads=[artifact,directfile,inp]
        else:
            opbase=BASE/reaction/'isolated-v1';inp=opbase/'inputs.json'
            payloads=[opbase/(name+'.npz') for name in ('ordinary-direct','jit','full-jacobian','jvp','full-vjp')]+[inp]
            row=dict(direct=np.load(payloads[0])['value'],jit=np.load(payloads[1])['value'],jacobian=np.load(payloads[2])['jacobian'],jvp=np.load(payloads[3])['jvp'],vjp=np.load(payloads[4])['vjp'],direction=np.load(payloads[3])['direction'],cotangent=np.load(payloads[4])['cotangent'])
        of=json.loads(inp.read_text());np.testing.assert_array_equal(of['vector'],[parameters[k] for k in KEYS]);assert of['parameters']==parameters and of['constants']==constants and of['lepton_mass']==ml
        if operator_rows:
            np.testing.assert_array_equal(row['direction'],operator_rows[0]['direction']);np.testing.assert_array_equal(row['cotangent'],operator_rows[0]['cotangent'])
        operator_rows.append(row)
        operator_sources[reaction]={str(path):sha(path) for path in payloads};references.update(operator_sources[reaction])
    additive={name:np.sum(np.stack([row[name] for row in operator_rows]),axis=0) for name in ('direct','jit','jacobian','jvp','vjp')}
    direction=operator_rows[0]['direction'];cotangent=operator_rows[0]['cotangent'];additive_errors=dict(direct=float(np.max(abs(additive['direct']-total))/abs(total)),jit=float(np.max(abs(additive['jit']-total))/abs(total)),jacobian=float(np.max(abs(additive['jacobian'][0]-jac)*scales/abs(total))),jvp=float(np.max(abs(additive['jvp']-additive['jacobian']@direction))/abs(total)),full_vjp=float(np.max(abs(additive['vjp']-additive['jacobian'].T@cotangent)*scales/abs(total))))
    assert max(additive_errors.values())<2e-8
    lhs=float(additive['jvp']@cotangent);rhs=float(direction@additive['vjp']);dot_error=abs(lhs-rhs)/np.sum(abs(direction*additive['vjp']));assert dot_error<2e-10
    out=BASE/'channel-sum-v1';out.mkdir(exist_ok=True);operator_artifact=out/'operators-additive.npz';tmp=out/'operators-additive.tmp.npz'
    np.savez_compressed(tmp,**additive,direction=direction,cotangent=cotangent,vector=np.asarray([parameters[k] for k in KEYS]),scales=scales,component_direct=np.stack([row['direct'] for row in operator_rows]),component_jit=np.stack([row['jit'] for row in operator_rows]),component_jacobian=np.stack([row['jacobian'] for row in operator_rows]),component_jvp=np.stack([row['jvp'] for row in operator_rows]),component_vjp=np.stack([row['vjp'] for row in operator_rows]));tmp.replace(operator_artifact)
    operator_evidence=dict(kind='Saved component additive contraction proof; no new model/operator evaluations or native configurations',shared_XML_vector=[parameters[k] for k in KEYS],shared_direction=direction.tolist(),shared_cotangent=cotangent.tolist(),errors=additive_errors,conditioned_adjoint_error=dot_error,artifact=dict(path=str(operator_artifact),sha256=sha(operator_artifact)),component_artifacts=operator_sources,raw_gradient_status='UNQUALIFIED',distinction='This is numerical family evidence using existing validated direct/JIT/Jac/JVP/VJP arrays; the seven component-helper unit tests are separate contract evidence.')
    # Exercise the public component-first helper on the actual saved ordinary
    # direct rows. Gradient and error metadata remain separate from .total.
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    from genie_diff_scanner.core import Prediction
    from genie_diff_scanner.models import strange_kaon_channel_sum as channel_model
    child_rows={}
    for reaction in ('NN','NP','PP'):
        if reaction=='NN':
            path=ROOT/'audit/resume-tranche-2026-11-01/strange-kaon-integrals/isolated-v3/ordinary-direct.npz'
            d=np.load(path);status=d['value_status'];gradient=d['gradient_status']
        else:
            path=BASE/reaction/'isolated-v1/ordinary-direct.npz'
            d=np.load(path);status=d['status'];gradient=d['gradient']
        child_rows[reaction]=Prediction(jnp.asarray(d['value']),jnp.asarray(status),jnp.asarray(gradient),jnp.asarray([jnp.nan]));references[str(path)]=sha(path)
    combined=channel_model.combine(child_rows)
    for i,reaction in enumerate(channel_model.REACTIONS):
        np.testing.assert_array_equal(combined.values[i],child_rows[reaction].values[0]);np.testing.assert_array_equal(combined.value_status[i],child_rows[reaction].value_status[0]);np.testing.assert_array_equal(combined.gradient_status[i],child_rows[reaction].gradient_status[0]);assert np.isnan(combined.errors[i])
    combined_total=float(combined.total);assert abs(combined_total-total)/abs(total)<2e-14
    helper=ROOT/'src/genie_diff_scanner/models/strange_kaon_channel_sum.py';references[str(helper)]=sha(helper)
    for path in sorted((ROOT/'src/genie_diff_scanner/core').glob('*.py')):references[str(path)]=sha(path)
    component_prediction=dict(values=np.asarray(combined.values).tolist(),value_status=np.asarray(combined.value_status).tolist(),gradient_status=np.asarray(combined.gradient_status).tolist(),errors=[None,None,None],total=combined_total,helper_sha256=sha(helper),same_profile_proof='External source/runtime/XML/constant/request identity checks in this receipt; the helper itself does not infer profile identity.')
    result=dict(passed=True,scope='Source-complete positive-neutrino CC single-kaon reaction sum only; C12 +14 E2. No inclusive/named-tune or stochastic Integral qualification.',value=float(total),native_value=native_sum['nominal'],units='GeV^-2 per nucleus',jacobian=jac.tolist(),value_refinement=vr,scaled_jacobian_refinement=gr,native_value_relative=ve,max_scaled_six_FD=max(x['scaled_error'] for x in checks),checks=checks,retained_child_positivity=child_positivity,operator_evidence=operator_evidence,component_prediction=component_prediction,component_order=['NN','NP','PP'],components={k:dict(value=v['fine']['value'],value_status=0,gradient_status=7,error=None,jacobian=v['fine']['jacobian'].tolist()) for k,v in components.items()},identities=identities,files=references,full_tune_qualified=False,new_native_configurations_for_sum=0,raw_gradient_status='UNQUALIFIED')
    out=BASE/'channel-sum-v1';out.mkdir(exist_ok=True);tmp=out/'result.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(out/'result.json');print(json.dumps({k:v for k,v in result.items() if k not in ('files','identities','checks')},indent=2))
if __name__=='__main__':main()
