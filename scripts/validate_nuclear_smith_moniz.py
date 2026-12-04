#!/usr/bin/env python3
"""Bounded direct Smith-Moniz3D native pilot; no derivative/utility-map closure."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz as sm
from genie_diff_scanner.models.nuclear_general import Target
from validate_nuclear_histogram_quadrature import slot,save
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');AUDIT=ROOT/'audit/full-port-execution-2026-10-31'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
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
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
 build_path=ROOT/'out/reference/nuclear-smith-moniz-build.json';build=json.loads(build_path.read_text());binary=ROOT/'out/reference/nuclear_smith_moniz'
 assert sha(binary)==build['binary_sha256'];assert all(sha(p)==v for p,v in build['sources'].items())
 prior=json.loads((AUDIT/'nuclear-qel-local/qualification-v1/identity.json').read_text());external={p:v for group in ('xml','pdg') for p,v in prior[group].items()}
 for relative in ('Physics/QuasiElastic/XSection/SmithMonizQELCCPXSec.cxx','Physics/QuasiElastic/XSection/SmithMonizQELCCPXSec.h','Physics/QuasiElastic/XSection/SmithMonizUtils.cxx','Physics/QuasiElastic/XSection/SmithMonizUtils.h','Physics/NuclearState/NuclearUtils.cxx','Physics/NuclearState/FermiMomentumTable.cxx','Physics/NuclearState/FermiMomentumTablePool.cxx'):
  p=GENIE/'src'/relative;external[str(p)]=sha(p)
 assert all(sha(p)==v for p,v in external.items())
 verify_xml_namespace(GENIE/'config',external)
 cases=[[12,6,probe,8.,.5,.3,.13,3] for probe in (12,-12,14,-14,16,-16)]
 cases += [[12,6,14,.8,.1,.08,.1,3],[12,6,14,8.,.5,.3,.4,3]]
 sources=[Path(__file__),build_path,ROOT/'src/genie_diff_scanner/models/nuclear_smith_moniz.py',ROOT/'src/genie_diff_scanner/models/free_weak.py',ROOT/'src/genie_diff_scanner/models/elastic_form_factors.py',ROOT/'src/genie_diff_scanner/models/nuclear_general.py',ROOT/'src/genie_diff_scanner/core/contracts.py',ROOT/'uv.lock']
 profiles=[('nominal',{}),('scale',{'QEL-CC-XSecScale':1.17}),('vud',{'CKM-Vud':.95})]
 identity={'files':{str(p):sha(p) for p in sources},'external':external,'cases':cases,'profiles':profiles,'jax':jax.__version__,'build':build,'gate':2e-11,
  'scope':'Initial direct C12 Smith-Moniz3D BBA07/Dipole, explicit table-mode utility with offset.025, eight points; no integrated/nuclear-utility/XML derivative acceptance'}
 identity=json.loads(json.dumps(identity))
 if out.exists():assert args.resume and json.loads((out/'identity.json').read_text())==identity
 else:out.mkdir(parents=True);save(out/'identity.json',identity)
 records=[]
 for label,override in profiles:
  request=out/f'{label}.txt';output=out/f'{label}.jsonl';receipt=out/f'{label}.receipt.json';text=''.join(' '.join(str(x) for x in row)+'\n' for row in cases)
  if request.exists():assert request.read_text()==text
  else:request.write_text(text)
  settings={'FermiMomentumTable':'Default','RFG-UseParametrization':0,'RFG-NucRemovalE@Pdg=1000060120':.025,**override}
  command=[str(binary),str(request),str(output)]+[f'{k}={v}' for k,v in settings.items()]
  with slot('Smith-Moniz native3D '+label):
   assert all(sha(p)==v for p,v in identity['files'].items())
   if receipt.exists():
    r=json.loads(receipt.read_text());assert r['command']==command and r['request_sha256']==sha(request) and r['output_sha256']==sha(output);assert all(sha(p)==v for p,v in r['images'].items())
   else:
    assert not output.exists(),'Preserve unreceipted output';start=time.monotonic()
    with (out/f'{label}.log').open('w') as log:r=subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT)
    assert r.returncode==0,'Inspect native log';meta=json.loads(output.read_text().splitlines()[0]);save(receipt,{'command':command,'request_sha256':sha(request),'output_sha256':sha(output),'seconds':time.monotonic()-start,'images':{p:sha(p) for p in meta['loaded_images'] if Path(p).is_file()}})
   meta,*rows=[json.loads(line) for line in output.read_text().splitlines()]
   assert len(rows)==len(cases) and all(row['valid_process'] for row in rows)
   assert meta['utility_registry']['FermiMomentumTable']['value']=='Default'
   assert str(meta['utility_registry']['RFG-UseParametrization']['value']).lower() in ('false','0')
   assert all(row['resolved_binding_energy']==.025 for row in rows)
   assert all(float(meta['registry'][k]['value'])==v for k,v in override.items())
  time.sleep(2)
  parameters={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in meta[group].items() if k in sm.PARAMETER_KEYS};assert set(parameters)==set(sm.PARAMETER_KEYS)
  constants=sm.Constants(*(meta[k] for k in sm.Constants._fields));values=[]
  with slot('Smith-Moniz pure3D '+label):
   for row,case in zip(rows,cases):
    assert [row[k] for k in ('a','z','probe','energy','q2','nu','momentum','dimension')]==case
    medium=sm.Medium(*(row[k] for k in ('initial_mass','final_mass','target_mass','lepton_mass','resolved_fermi_momentum','resolved_binding_energy')))
    spec=sm.Spec(Target(row['a'],row['z'],row['probe']>0),row['probe'])
    result=jax.jit(lambda:sm.density(parameters,medium,spec,row['energy'],row['q2'],row['nu'],row['momentum'],constants=constants))()
    value=float(result.total);assert row['value'] is not None and np.isfinite(value)
    error=abs(value-row['value'])/max(abs(row['value']),1e-28);assert error<identity['gate'],(label,case,value,row['value'],error)
    assert int(result.gradient_status[0]) in (6,7)
    values.append({'case':case,'native':row['value'],'pure':value,'relative':error,'resolved_kf':row['resolved_fermi_momentum'],'resolved_removal':row['resolved_binding_energy']})
   record={'profile':label,'parameters':parameters,'values':values};save(out/f'{label}-comparison.json',record);records.append(record);print({'profile':label,'points':len(values),'max_relative':max(x['relative'] for x in values)},flush=True)
  time.sleep(2)
 nominal,scaled,vud=records
 assert np.array_equal([x['native'] for x in nominal['values']],[x['native'] for x in scaled['values']])
 for a,b in zip(nominal['values'],vud['values']):
  np.testing.assert_allclose(b['native'],a['native']*(vud['parameters']['CKM-Vud']/nominal['parameters']['CKM-Vud'])**2,rtol=3e-14,atol=1e-28)
 save(out/'summary.json',{'passed':True,'pilot_only':True,'scope':identity['scope'],'native_points':len(cases)*len(profiles),'max_native_relative':max(v['relative'] for r in records for v in r['values']),'three_d_scale_inactive_native_bitexact':True,'vud_squared_native_scaling':True,'gradient_acceptance':False,'utility_map_acceptance':False,'integrated_acceptance':False})
 print('Smith-Moniz direct3D value pilot complete; no gradient/integral qualification',flush=True)
if __name__=='__main__':main()
