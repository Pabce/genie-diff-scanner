#!/usr/bin/env python3
"""Native table/parametrized Smith-Moniz utility selection and target pilot."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz as sm,nuclear_smith_moniz_projection as projection
from genie_diff_scanner.models.nuclear_general import Target
from validate_nuclear_histogram_quadrature import slot,save
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz';GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
def verify_xml_namespace(root, locked):
    """Reject added/removed XML candidates before native use or cached resume."""
    root=Path(root)
    expected={str(Path(p)) for p in locked if Path(p).suffix=='.xml' and Path(p).is_relative_to(root)}
    current={str(p) for p in root.rglob('*.xml') if p.is_file()}
    if current!=expected:
        raise RuntimeError('Native XML namespace changed: added='+repr(sorted(current-expected))+' removed='+repr(sorted(expected-current)))
    return sorted(current)


def verify_guarded_files(files):
    """Accept only the explicitly preserved guard-only processor transition.

    Models/runtime/assets must still match directly. The immutable prior pilot
    identity stays intact; a new processing identity records this bridge.
    """
    bridge_path=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz/namespace-guard-v1/bridge.json'
    bridge=json.loads(bridge_path.read_text())
    for name,digest in files.items():
        if sha(name)==digest:continue
        record=bridge['processors'][str(Path(name))]
        assert digest==record['before_sha256'] and sha(name)==record['after_sha256']
        assert sha(record['snapshot'])==digest
    return True


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 original=read(BASE/'pilot-v2/identity.json');build_path=ROOT/'out/reference/nuclear-smith-moniz-utility-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_smith_moniz_utility'
 assert sha(binary)==build['binary_sha256'] and all(sha(p)==v for p,v in build['sources'].items());assert all(sha(p)==v for p,v in original['external'].items())
 verify_xml_namespace(GENIE/'config',original['external'])
 cases=[[a,z,probe,8.,.5,.3,.13,3] for a,z in ((4,2),(12,6),(13,6),(16,8),(40,18),(56,26),(208,82)) for probe in (14,-14)]
 profiles=[{'name':f'{table}-param{param}','table':table,'param':param,'overrides':{}} for table in ('Default','SuSA') for param in (False,True)]
 profiles += [{'name':'same-Z-negative-clamp','table':'Default','param':False,'overrides':{'RFG-NucRemovalE@Pdg=1000060120':-.02,'RFG-NucRemovalE@Pdg=1000060130':.04}}, {'name':'live-C12-table-cells','table':'SuSA','param':False,'overrides':{'KF@1000060120:p':.245,'KF@1000060120:n':.239}}]
 paths=[Path(__file__),build_path,ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz.py',ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz_projection.py',ROOT/'src/genie_diff_scanner/models/nuclear_general.py',ROOT/'src/genie_diff_scanner/models/free_weak.py',ROOT/'src/genie_diff_scanner/models/elastic_form_factors.py',ROOT/'src/genie_diff_scanner/core/contracts.py']
 identity={'files':{str(p):sha(p) for p in paths},'build':build,'external':original['external'],'cases':cases,'profiles':profiles,'value_gate':2e-11,'utility_relative_gate':3e-14,'scope':'Seven nuclear targets, both CC species, two actual named tables/parametrization selectors, native per-Z clamp and explicit C12 table cells; value/domain pilot only'}
 if out.exists():assert args.resume and read(out/'identity.json')==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 records=[]
 for index,profile in enumerate(profiles):
  folder=out/profile['name'];folder.mkdir(exist_ok=True);complete=folder/'summary.json'
  if complete.exists():
   record=read(complete);assert all(sha(p)==v for p,v in record['files'].items());records.append(record);continue
  request=folder/'request.txt';output=folder/'native.jsonl';receipt=folder/'native.receipt.json';content=''.join(' '.join(str(x) for x in case)+'\n' for case in cases)
  if request.exists():assert request.read_text()==content
  else:request.write_text(content)
  settings={'FermiMomentumTable':profile['table'],'RFG-UseParametrization':int(profile['param']),**profile['overrides']};command=[str(binary),str(request),str(output)]+[f'{k}={v}' for k,v in settings.items()]
  with slot(f'Smith-Moniz utility native {index+1}/{len(profiles)} '+profile['name']):
   assert all(sha(p)==v for p,v in identity['files'].items())
   if receipt.exists():
    rec=read(receipt);assert rec['command']==command and rec['request_sha256']==sha(request) and rec['output_sha256']==sha(output);assert all(sha(p)==v for p,v in rec['images'].items())
   else:
    assert not output.exists();start=time.monotonic()
    with (folder/'native.log').open('w') as log:p=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT)
    assert p.returncode==0,'Inspect retained native output';meta=json.loads(output.read_text().splitlines()[0]);save(receipt,{'command':command,'request_sha256':sha(request),'output_sha256':sha(output),'seconds':time.monotonic()-start,'images':{p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}})
   meta,*rows=[json.loads(s) for s in output.read_text().splitlines()];assert len(rows)==len(cases) and all(r['valid_process'] for r in rows)
   assert meta['fermi_table_name']==profile['table'] and meta['table_fallback_allowed'] is False
   assert (str(meta['utility_registry']['RFG-UseParametrization']['value']).lower() in ('1','true'))==profile['param']
   table={int(k):tuple(v) for k,v in meta['table_entries'].items()}
   for key,value in profile['overrides'].items():
    if key.startswith('KF@'):
     pdg,species=key[3:].split(':');assert table[int(pdg)][int(species=='n')]==value
    else:assert float(meta['utility_registry'][key]['value'])==value
  time.sleep(2)
  parameters={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in meta[group].items() if k in sm.PARAMETER_KEYS};assert set(parameters)==set(sm.PARAMETER_KEYS)
  constants=sm.Constants(*(meta[k] for k in sm.Constants._fields));registry={k:float(v['value']) for k,v in meta['utility_registry'].items() if k.startswith('RFG-NucRemovalE@Pdg=')};comparisons=[]
  with slot('Smith-Moniz utility pure '+profile['name']):
   for case,row in zip(cases,rows):
    assert [row[k] for k in ('a','z','probe','energy','q2','nu','momentum','dimension')]==case
    target=Target(row['a'],row['z'],row['probe']>0);utility=projection.resolve_utility(registry,table,target,use_parametrization=profile['param'])
    expected=np.array([row['resolved_fermi_momentum'],row['resolved_binding_energy']]);actual=np.array(utility[:2],dtype=float);np.testing.assert_allclose(actual,expected,rtol=3e-14,atol=1e-17)
    medium=sm.Medium(*(row[k] for k in ('initial_mass','final_mass','target_mass','lepton_mass')),utility.fermi_momentum,utility.binding_energy)
    value=float(jax.jit(lambda:sm.density(parameters,medium,sm.Spec(target,row['probe']),row['energy'],row['q2'],row['nu'],row['momentum'],constants=constants))().total)
    assert row['value'] is not None and np.isfinite(value);error=abs(value-row['value'])/max(abs(row['value']),1e-28);assert error<2e-11,(case,error)
    comparisons.append({'case':case,'kf':float(utility.fermi_momentum),'removal':float(utility.binding_energy),'kf_source':utility.fermi_source,'removal_source':utility.removal_source,'native':row['value'],'pure':value,'relative_error':error})
   record={'name':profile['name'],'comparisons':comparisons,'files':{str(p):sha(p) for p in folder.iterdir() if p.suffix in ('.json','.jsonl','.txt')}};save(complete,record);records.append(record);save(out/'progress.json',{'completed_profiles':len(records),'required':len(profiles)});print({'profile':profile['name'],'points':len(rows),'maximum_relative':max(c['relative_error'] for c in comparisons)},flush=True)
  time.sleep(2)
 save(out/'summary.json',{'passed':True,'pilot_only':True,'scope':identity['scope'],'profiles':len(profiles),'native_points':len(cases)*len(profiles),'maximum_value_relative':max(c['relative_error'] for r in records for c in r['comparisons']),'table_derivatives_qualified':False,'all_target_gradients_qualified':False,'full_total_qualified':False})
if __name__=='__main__':main()
