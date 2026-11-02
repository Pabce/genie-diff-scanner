#!/usr/bin/env python3
"""Independent NumPy readback of finite dark-DIS native stencils and operators.

Reads saved active quadrature nodes/weights and native archives. Does not
execute JAX kernels, native processes or an event/total integrator.
"""
import argparse,gzip,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--isolated',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();campaign=a.campaign.resolve();isolated=a.isolated.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    summary=read(campaign/'summary.json');assert summary['state']=='native_XML_passed';identity=read(campaign/'identity.json');assert all(sha(p)==h for p,h in identity.items());ni=read(campaign/'native/identity.json');cache=campaign/'native/cache';assert all(sha(p)==h for p,h in ni['files'].items());assert all(sha(p)==h for p,h in ni['configuration_namespace']['files'].items());assert {str(p.resolve()):sha(p) for root in ni['configuration_namespace']['roots'] for p in Path(root).glob('*.xml') if p.is_file()}==ni['configuration_namespace']['files'];images={};vectors=0;rows=0;errors=[];checks=[];files={}
    def observed(label,tag):
        nonlocal vectors,rows
        path=campaign/f'{label}-{tag}.json';r=read(path);nodes=Path(r['nodes_path']);assert sha(nodes)==r['nodes_sha256'];z=np.load(nodes);key=r['native_cache_key'];receipt=cache/(key+'.json');archive=cache/(key+'.json.gz');rr=read(receipt);assert sha(archive)==rr['output_sha256'];request=rr['request'];raw=json.loads(gzip.decompress(archive.read_bytes()));h=raw[0];values=raw[1:];assert len(values)==len(z['weight'])==r['rows']==len(request['rows']);images.update(rr['loaded_image_hashes']);p=r['processing']['parameters']
        assert request['identity']==summary['native_identity_hash'] and request['model']==label
        hit=2212 if label=='Velocity0' else 2112
        assert all(row[:4]==[1000060120,hit,2000010000,20.] and row[6:]==[0,0,0,0] for row in request['rows'])
        assert all(r['hit_mass']==h['proton_mass' if hit==2212 else 'neutron_mass'] for r in values)
        for group,key in [('cross_section','registry'),('structure','sf_registry'),('pdf','pdf_registry')]:
            for k,v in p[group].items():assert h[key][k]['value']==v and request['overrides'][{'cross_section':'own','structure':'sf','pdf':'pdf'}[group]+':'+k]==v
        assert h['algorithm']=='genie::QPMDMDISPXSec' and h['configuration']==label and h['sf_algorithm']=='genie::BYStrucFunc' and h['pdf_algorithm']=='genie::BYPDF' and h['charm_algorithm']=='genie::AivazisCharmPXSecLO';assert h['dark_mass']==.1 and h['mediator_mass']==.3
        for k,v in {'IncludeR':True,'IncludeNuclMod':True,'Use2016Corrections':False,'Charm-Prod-Off':False}.items():assert h['sf_registry'][k]['value']==v
        for filename,resolved in h['resolved_xml'].items():assert resolved in ni['files'] or resolved in ni['configuration_namespace']['files']
        np.testing.assert_array_equal(z['x'],np.array(request['rows'])[:,4]);np.testing.assert_array_equal(z['y'],np.array(request['rows'])[:,5]);assert np.all(z['weight']>0)
        assert all(x['valid_process'] and x['valid_kinematics'] and x['charm_value']==0 and 1.4<=x['w']<=1.8 and .5<=x['q2']<=1.2 for x in values)
        total=float(np.dot(np.array([x['value'] for x in values]),z['weight']));assert total==r['value'];vectors+=1;rows+=len(values)
        if vectors%20==0:
            progress=dict(native_vectors=vectors,native_rows=rows,phase='independent_numpy_native_readback');(out/'progress.json').write_text(json.dumps(progress)+'\n');print(progress,flush=True)
        for pp in (path,nodes,receipt,archive):files[str(pp)]=sha(pp)
        return total,r
    for mode in (0,2):
        label=f'Velocity{mode}';baseline,record=observed(label,'baseline');fine=record['processing']['q_order'];coarse=read(campaign/'processing-config.json')['orders'][0];b=np.load(campaign/f'{label}-order{fine}.npz');c=np.load(campaign/f'{label}-order{coarse}.npz');names=read(campaign/f'{label}-order{fine}.json')['names'];den=max(abs(baseline),1e-25);scales=np.maximum(abs(b['vector']),.1);assert abs(float(b['value'])-baseline)/den<3e-10
        vr=float(abs(b['value']-c['value'])/den);jr=float(np.max(abs(b['jacobian']-c['jacobian'])*scales/den));assert vr<2e-7 and jr<3e-6
        per=[]
        for j,(group,key) in enumerate(names):
            for fraction in (5e-5,1.25e-5):
                h=fraction*scales[j];minus,m=observed(label,f'xml{j}-step{fraction}-sign-1');plus,p=observed(label,f'xml{j}-step{fraction}-sign1');expect=b['vector'].copy()
                for sign,r in ((-1,m),(1,p)):
                    actual=np.array([r['processing']['parameters'][g][k] for g,k in names]);expect=b['vector'].copy();expect[j]+=sign*h;np.testing.assert_array_equal(actual,expect)
                fd=(plus-minus)/(2*h);err=float(abs(fd-b['jacobian'][j])*scales[j]/den);assert err<3e-5;errors.append(err);per.append(dict(group=group,key=key,fraction=fraction,scaled_error=err,derivative=float(b['jacobian'][j])))
        inp=read(isolated/f'{label}-input.json');result=read(isolated/f'{label}-input-result.json');operators=isolated/f'{label}-input-operators.npz';assert result['passed'] and result['python_isolated'] and sha(operators)==result['operators_sha256'];assert sha(isolated/f'{label}-input.json')==result['input_sha256'];assert inp['energy']==20. and inp['w_bounds']==[1.4,1.8] and inp['q2_bounds']==[.5,1.2] and inp['q_order']==fine and inp['x_order']==fine;np.testing.assert_array_equal(inp['vector'],b['vector']);np.testing.assert_array_equal(inp['jacobian'],b['jacobian']);assert sha(inp['asset_path'])==inp['asset_sha256'];ir=read(isolated/f'{label}-receipt.json');assert sha(isolated/f'{label}-input-result.json')==ir['result_sha256'] and all(sha(p)==h for p,h in ir['identity'].items());assert ir['command'][1]=='-I';files.update(ir['identity']);files[str(isolated/f'{label}-receipt.json')]=sha(isolated/f'{label}-receipt.json');assert all(sha(p)==h for p,h in result['production_source_hashes'].items());op=np.load(operators);np.testing.assert_array_equal(op['saved_jacobian'][0],b['jacobian']);assert np.max(abs(op['jvp']-op['saved_jacobian']@op['direction']))/den<2e-8;assert np.max(abs(op['vjp']-op['saved_jacobian'].T@op['cotangent'])*scales)/den<2e-8;assert not result['forbidden_attempts'] and not result['native_images'] and not result['native_modules'] and not result['reference_reads'];inactive_own={'DIS-CC-XSecScale','DIS-NC-XSecScale','DIS-EM-XSecScale','WeinbergAngle'}|({'DarkScalarCharge'} if mode==0 else {'DarkLeftCharge','DarkRightCharge'});inactive_sf={'CKM-Vcd','CKM-Vcs','CKM-Vud','CKM-Vus','Charm-Mass','WeinbergAngle','PDF-Q2min'}
        physically_inactive=[j for j,(g,k) in enumerate(names) if (g=='cross_section' and k in inactive_own) or (g=='structure' and k in inactive_sf)]
        inactive_residual=max(float(abs(b['jacobian'][j])*scales[j]/den) for j in physically_inactive);assert inactive_residual<3e-6
        checks.append(dict(profile=label,value=baseline,refinement=dict(value=vr,full_jacobian=jr),checks=per,physically_inactive=[names[j] for j in physically_inactive],active_coordinates=[names[j] for j in range(len(names)) if j not in physically_inactive],inactive_max_scaled_rule_residual=inactive_residual,inactive_note='SF PDF-Q2min=.8 is masked byPDFfloor=.91;redundantmovingnumericalpanel leaves tinyfiniteorderresidual,coveredbyrefinementbudget.Otherinactivecolumns exactlyzero.'))
        for pp in (campaign/f'{label}-order{fine}.npz',campaign/f'{label}-order{fine}.json',campaign/f'{label}-order{coarse}.npz',campaign/f'{label}-order{coarse}.json',isolated/f'{label}-input.json',isolated/f'{label}-input-result.json',operators):files[str(pp)]=sha(pp)
    assert all(sha(p)==h for p,h in images.items());files.update(images);files.update(identity);files.update(ni['files']);files.update(ni['configuration_namespace']['files']);files[str(Path(__file__).resolve())]=sha(__file__)
    test_path=campaign.parent/'tests-v1/result.json';tests=read(test_path);assert tests['passed'] and tests['count']==8 and all(sha(p)==h for p,h in tests['sources'].items());files[str(test_path)]=sha(test_path)
    result=dict(passed=True,focused_tests=tests['count'],profiles=checks,native_vectors=vectors,native_rows=rows,loaded_images=len(images),two_step_checks=len(errors),max_native_fd_scaled=max(errors),units='GeV^-2 per stationary C12 nucleus',scope='Two positive-dark chiral E20 W[1.4,1.8]/Q²[.5,1.2] finite bins,Velocity0p/Velocity2n,BY/BYPDF,fixed .1/.3masses,.8/.91floors;all28consumercoordinates;12x12→20x20refinement;isolatedeager/JIT/JVP/fullVJP;no owningtotal,nuclearmotion,massderivatives or fulltune',files=files)
    (out/'seal.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('files','profiles')},indent=2))
if __name__=='__main__':main()
