#!/usr/bin/env python3
"""Read-only arithmetic review of compiled MEC and original native FD caches.

No JAX or native process is imported/launched. Canonical compressed original
outputs are used to rebuild the selected values, refinements and two-step FD.
"""
from pathlib import Path
import argparse,ast,gzip,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/mec-general/susa-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def raw(p):return [json.loads(s) for s in gzip.decompress(Path(p).read_bytes()).splitlines()]
def parameters(request):
    return {r[1]:r[3] for r in request['overrides'] if r[2]=='double'}|request['kf']
def close(a,b,scale=1.,tol=3e-8):
    error=float(np.max(abs(np.asarray(a)-np.asarray(b))*scale));assert error<tol,error
    return error

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();campaign=a.campaign.resolve()
    summary=read(campaign/'summary.json');identity=read(campaign/'identity.json');evidence=read(campaign/'saved-evidence.json');assert summary['passed'] and summary['profiles']==5
    for mapping in (summary['files'],identity['sources'],evidence['files']):
        for p,h in mapping.items():assert sha(p)==h,p
    assert sha(campaign/'saved-evidence.json')==identity['saved_evidence_sha256']
    bridge=evidence['source_bridge'];assert bridge['historical_sha256']=='52ea6eeed4c2ce7e082809afe512391a2972a3e18a1a0c62a9f9847cb7ca07ab'
    assert sha(bridge['path'])==bridge['current_sha256']
    tree=ast.parse(Path(bridge['path']).read_text())
    for name,h in bridge['identical_AST_dependencies'].items():assert hashlib.sha256(ast.dump(next(n for n in tree.body if getattr(n,'name',None)==name),include_attributes=False).encode()).hexdigest()==h
    caches=[]
    for item in evidence['native_cache']:
        receipt=read(item['receipt']);assert sha(item['output'])==receipt['output_sha256']
        caches.append((receipt['request'],item['output']))
    results={};checks=[];max_saved=max_products=0.
    columns=read(BASE/'required-xml-columns.json')
    for name in identity['fixture_names']:
        unit=campaign/name;f=read(unit/'fixture.json');r=json.loads(gzip.decompress((unit/'result.json.gz').read_bytes()));receipt=read(unit/'receipt.json')
        assert receipt['passed'] and receipt['identity_sha256']==sha(campaign/'identity.json') and receipt['result_sha256']==sha(unit/'result.json.gz') and receipt['fixture_sha256']==sha(unit/'fixture.json')
        assert r['passed'] and r['isolated'] and not r['reference_reads'] and not r['native_modules'] and not r['forbidden_attempts']
        assert r['cwd']==r['home']==receipt['cwd'] and Path(r['cwd']).is_absolute() and not r['cwd'].startswith('/var/')
        assert set(receipt['environment'])=={'HOME','PATH','LANG','JAX_PLATFORMS'}
        assert r['explicit_asset_reads']==[f['spec']['assets'][0]['path']]
        for image in r['loaded_images']:assert not any(s in image for s in ('/genie-dev/','/Cellar/root/','libGFw','libGPh','libLHAPDF','libAPFEL'))
        for path,h in r['production_source_hashes'].items():assert sha(path)==h
        assert np.all(np.asarray(r['value_status'])<=1) and np.all(np.asarray(r['gradient_status'])<=1)
        # Preserve the baseline child's numerical statuses. They do not certify
        # native agreement; unlike QE this accepted child does not return 7.
        assert np.all(np.asarray(r['raw_gradient_status'])<=1)
        p=f['spec']['parameters'];keys=sorted(p);assert r['parameter_names']==r['free_parameters']==keys
        expected=np.asarray(f['expected']);den=max(abs(expected).max(),1e-24);scale=np.maximum(np.abs([p[k] for k in keys]),.001)
        value=close(r['values'],expected,1/den,3e-10);direct=close(r['direct_unwrapped_values'],expected,1/den,3e-10)
        saved=close(r['jacobian'],f['jacobian'],scale/den)
        products=max(close(r['jvp'],np.asarray(f['jacobian'])@np.asarray(r['direction']),1/den),close(r['basis_vjp'],f['jacobian'],scale/den))
        max_saved=max(max_saved,saved);max_products=max(max_products,products)
        if name.startswith('point-'):
            row=[f['target'],f['probe'],*f['points'][0],0,0];index=columns['points'].index(row)
            def native(pp):
                matches=[path for request,path in caches if request['rows']==columns['points'] and parameters(request)==pp]
                assert len(matches)==1,len(matches)
                return raw(matches[0])[1+index]['value']
            baseline=native(columns['parameters']);close(baseline,expected[0],1/den,1e-10)
            for key in keys:
                record=next(c for c in columns['records'] if c['column']==key)
                for step in record['steps']:
                    plus=dict(columns['parameters']);minus=dict(plus);h=step['step'];plus[key]+=h;minus[key]-=h
                    fd=(native(plus)-native(minus))/(2*h)
                    close(fd,step['native_fd'][index],max(abs(p[key]),.001)/den,1e-12)
                    error=close(fd,np.asarray(r['jacobian'])[0,keys.index(key)],max(abs(p[key]),.001)/den,2e-5)
                    checks.append(dict(profile=name,key=key,step=h,max_scaled=error,kind='point'))
        else:
            projection=next(c for c in read(BASE/'projections.json') if c['probe']==f['probe'])
            def integrals(pp):
                matches=[(request,path) for request,path in caches if len(request['rows'])>100 and request['rows'][0][:3]==[f['target'],f['probe'],f['points'][0][0]] and parameters(request)==pp]
                assert matches
                answer=[]
                for request,path in matches:
                    output=raw(path);assert len(output)==len(request['rows'])+2
                    # Rebuild original weighted guard integral independently.
                    weights=np.asarray([row[5] for row in request['rows']]);density=np.asarray([row['value']*row['jacobian'] for row in output[1:-1]])
                    rebuilt=float(weights@density);close(rebuilt,output[-1]['weighted_integral'],1/den,1e-12)
                    answer.append((len(request['rows']),rebuilt))
                return sorted(answer)
            baseline=integrals(p);assert len(baseline)==2
            close(baseline[-1][1],projection['native'],1/den,1e-12)
            close(abs(baseline[-1][1]-baseline[0][1]),projection['native_refinement_difference'],1/den,1e-12)
            close(r['errors'],projection['standalone_refinement_difference'],1/den,1e-12)
            for record in projection['fd']:
                key=record['parameter']
                for step in record['steps']:
                    plus=dict(p);minus=dict(p);h=step['step'];plus[key]+=h;minus[key]-=h
                    left,right=integrals(minus),integrals(plus);assert len(left)==len(right)==1
                    fd=(right[0][1]-left[0][1])/(2*h)
                    close(fd,step['native_fd'],max(abs(p[key]),.001)/den,1e-10)
                    error=close(fd,np.asarray(r['jacobian'])[0,keys.index(key)],max(abs(p[key]),.001)/den,3e-4)
                    checks.append(dict(profile=name,key=key,step=h,max_scaled=error,kind='bin'))
        results[name]=dict(value_scaled=value,direct_unwrapped_scaled=direct,jacobian_scaled=saved,products_scaled=products)
    assert len(checks)==54
    report=dict(passed=True,native_or_JAX_reruns=0,profiles=results,point_profile_coordinate_entries=15,bin_profile_coordinate_entries=12,unique_selected_XML_coordinates=8,two_step_native_checks=len(checks),max_saved_jacobian_scaled=max_saved,max_operator_scaled=max_products,max_native_fd_scaled=max(c['max_scaled'] for c in checks),checks=checks,campaign_summary_sha256=sha(campaign/'summary.json'),review_source_sha256=sha(__file__),scope='Baseline compiled MEC only; diagnostic weak, finite bins not native totals, optional W maps rejected; no tune/composition promotion')
    output=a.output.resolve();output.parent.mkdir(parents=True,exist_ok=True);tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(output)
    print('Compiled MEC arithmetic review passed:',len(checks),'two-step column comparisons; no native or JAX runs',flush=True)
if __name__=='__main__':main()
