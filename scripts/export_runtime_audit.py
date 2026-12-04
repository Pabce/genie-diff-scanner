#!/usr/bin/env python3
"""Checkpoint a bounded G21 registry/probe audit, with one process per vector."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
CONSUMERS = {
    'DIS-EM-XSecScale': ['QPMDISPXSec'],
    'NRB-EM-XSecScale': ['KNOTunedQPMDISPXSec'],
    'RES-EM-XSecScale': ['BergerSehgalRESPXSec2014'],
    'RES-Mv': ['BergerSehgalRESPXSec2014'],
    'RES-Omega': ['BergerSehgalRESPXSec2014'],
    'Wcut': ['BergerSehgalRESPXSec2014', 'KNOTunedQPMDISPXSec', 'AGKYLowW2019'],
    'QEL-EM-XSecScale': ['SuSAv2QELPXSec'],
    'MEC-EM-XSecScale': ['SuSAv2MECPXSec'],
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def write(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--tune', default='G21_11a_00_000')
    p.add_argument('--target', type=int, default=1000060120)
    p.add_argument('--energy', type=float, default=2.222)
    p.add_argument('--em-q2-min', type=float, default=0.02)
    args = p.parse_args()
    genie = Path(os.environ['GENIE']).resolve()
    binary = ROOT/'out/reference/export_genie_runtime'
    # This reference profile intentionally excludes ambient XML overrides.
    if any(os.environ.get(k) for k in ('GXMLPATH', 'GENIE_REWEIGHT', 'GENIE_PDG_TABLE')):
        p.error('Unset GXMLPATH, GENIE_REWEIGHT and GENIE_PDG_TABLE for this controlled profile')
    scope = json.loads((ROOT/'config/audit-scope.json').read_text())
    # Lock config plus model sources/assets before any expensive work. A
    # conservative config hash covers GENIE\'s eager pool loading; no payload copied.
    inputs = sorted(set([genie/x for x in scope['genie_files']+[
        'src/Framework/Interaction/KPhaseSpaceCuts.cxx']] + list((genie/'config').rglob('*.xml'))))
    inputs += [genie/x['path'] for x in scope['assets'] if (genie/x['path']).is_file()]
    inputs += sorted((genie/'lib').glob('*.dylib'))
    identity = {
        'profile': {'tune':args.tune, 'target':args.target, 'energy_GeV':args.energy,
                    'em_q2_min':args.em_q2_min, 'generator_list':'EM', 'probe':11},
        'adapter_sha256':sha(binary), 'adapter_source_sha256':sha(ROOT/'reference/export_genie_runtime.cxx'),
        'runner_sha256':sha(Path(__file__)),
        'build_command':json.loads((ROOT/'out/reference/build-command.json').read_text()),
        'benchmark_sha256':sha(ROOT/'config/g21-fit-benchmark.json'),
        'scope_sha256':sha(ROOT/'config/audit-scope.json'),
        'inputs':{str(x):sha(x) for x in inputs if x.is_file()},
    }
    out = args.output.resolve()
    if out.exists():
        if not args.resume: p.error('Output exists; use --resume only for matching receipts')
        if json.loads((out/'identity.json').read_text()) != identity:
            p.error('Resume identity mismatch; choose a fresh output directory')
    else:
        out.mkdir(parents=True);write(out/'identity.json',identity)
    benchmark = json.loads((ROOT/'config/g21-fit-benchmark.json').read_text())
    values = {x['genie_name']:x['user_supplied_nominal'] for x in benchmark['parameters']}
    # Wcut perturbation deliberately crosses the 1.705 GeV probe.
    cases = [('baseline', None, None)] + [(k,k,1.01*v) for k,v in values.items()]
    snapshots = {}
    env = os.environ.copy()
    # GENIE logs actual library/tensor initialization to the per-case log.
    for label,key,value in cases:
        dest=out/(label+'.json'); receipt=out/(label+'.receipt.json')
        command=[str(binary),str(dest.with_suffix('.partial.json')),args.tune,str(args.target),str(args.energy),f'--em-q2-min={args.em_q2_min}']
        if key: command.append(f'{key}={value:.17g}')
        if receipt.exists():
            rec=json.loads(receipt.read_text())
            if not dest.exists() or sha(dest)!=rec['sha256'] or command!=rec['command']:
                raise RuntimeError('Invalid case receipt: '+label)
            print('Reusing verified '+label,flush=True)
        else:
            if dest.exists() or Path(command[1]).exists() or (out/(label+'.log')).exists():
                raise RuntimeError('Unreceipted partial case; preserve and inspect: '+label)
            print('Exporting '+label,flush=True);start=time.monotonic()
            with (out/(label+'.log')).open('w') as log:
                process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                while True:
                    try: code=process.wait(timeout=20);break
                    except subprocess.TimeoutExpired:
                        print(f'{label}: still running ({time.monotonic()-start:.0f}s)',flush=True)
            if code: raise RuntimeError(f'{label} failed with status {code}; inspect preserved log')
            data=json.loads(Path(command[1]).read_text())
            if data['legacy_q2_min']!=args.em_q2_min or any(x['service_q2_min']!=args.em_q2_min for x in data['interactions']):
                raise RuntimeError('Legacy and service cuts disagree; no acceptance')
            Path(command[1]).replace(dest)
            write(receipt,{'command':command,'sha256':sha(dest),'seconds':time.monotonic()-start})
        snapshots[label]=json.loads(dest.read_text())
    base=snapshots['baseline']; checks=[]
    processes={i['index']:i['process'] for i in base['interactions']}
    expected_processes={k:{'DIS'} if k.startswith(('DIS','NRB')) else
                        {'RES','DIS'} if k=='Wcut' else
                        {'QE'} if k.startswith('QEL') else
                        {'MEC'} if k.startswith('MEC') else {'RES'} for k in CONSUMERS}
    for key, consumers in CONSUMERS.items():
        data=snapshots[key];wanted=1.01*values[key];matched=[]
        for consumer in consumers:
            nodes=[n for n in data['nodes'] if n['algorithm']=='genie::'+consumer]
            if not nodes or any(n['registry'].get(key,{}).get('value')!=wanted for n in nodes):
                raise RuntimeError('Override not resolved at consumer '+consumer+': '+key)
            matched.extend(n['id'] for n in nodes)
        changed=[]
        if len(data['direct_model_probes'])!=len(base['direct_model_probes']):
            raise RuntimeError('Probe alignment changed')
        for a,b in zip(base['direct_model_probes'],data['direct_model_probes']):
            if any(a[k]!=b[k] for k in ('interaction_index','coordinate','phase_space')):
                raise RuntimeError('Probe identity changed')
            if abs(a['value_nb_native_density']-b['value_nb_native_density'])>1e-10*max(abs(a['value_nb_native_density']),abs(b['value_nb_native_density']),1e-20):
                changed.append({'interaction_index':a['interaction_index'],'coordinate':a['coordinate'],
                                'baseline':a['value_nb_native_density'],'perturbed':b['value_nb_native_density']})
        if not changed:raise RuntimeError('No measured probe response for '+key)
        changed_processes=Counter(processes[x['interaction_index']] for x in changed)
        if set(changed_processes)!=expected_processes[key]:
            raise RuntimeError('Unexpected affected components for '+key)
        if key.endswith('XSecScale') and any(not math.isclose(x['perturbed'],1.01*x['baseline'],rel_tol=1e-11) for x in changed):
            raise RuntimeError('Scale-response mismatch for '+key)
        checks.append({'parameter':key,'value':wanted,'consumer_nodes':matched,
                       'changed_probe_count':len(changed),'changed_processes':dict(changed_processes),'examples':changed[:4]})
    dependencies=defaultdict(list)
    for n in base['nodes']:
        for key,v in n['registry'].items():
            dependencies[key].append({'node':n['id'],'algorithm':n['algorithm'],'config':n['config'],**v})
    read_sites=json.loads((ROOT/'audit/local-g21-2026-10-29/parameter-read-sites.json').read_text())
    candidate_sites=defaultdict(list)
    for site in read_sites:
        if site['literal_key']:candidate_sites[site['literal_key']].append(site)
    categories={'double':'continuous_or_numerical_candidate','int':'integer_or_numerical_candidate',
                'bool':'discrete_switch','alg':'algorithm_selector','string':'string_or_asset_selector'}
    write(out/'parameter-dependencies.json',{
        'meaning':'Resolved registry presence and configured edges; not a dynamic read trace or proof of EM sensitivity.',
        'parameters':{k:{'resolved_occurrences':v,
                           'type_categories':sorted({categories.get(x['type'],'opaque') for x in v}),
                           'candidate_source_read_sites':candidate_sites[k],
                           'coverage':'reference_response_verified' if k in CONSUMERS else 'unreviewed',
                           'differentiable_G21_implementation':False} for k,v in sorted(dependencies.items())},
        'source_read_site_evidence':'../local-g21-2026-10-29/parameter-read-sites.json; lexical candidates, not active call traces',
        'edges':base['edges'],
        'verified_benchmark_consumers':checks,
        'unresolved':['Hard-coded constants','Inactive branches versus active reads for non-benchmark parameters',
                      'Parameters embedded in tensor/PDF production','Student runtime equivalence'],
    })
    paths=set(x for x in base['loaded_images'] if Path(x).is_file())
    images={x:sha(x) for x in sorted(paths)}
    xml={k:{'path':v,'exists':Path(v).is_file(), 'sha256':sha(v) if Path(v).is_file() else None}
         for k,v in base['resolved_xml'].items()}
    tensor_paths=set()
    for line in (out/'baseline.log').read_text().splitlines():
        if line.startswith('table_file_name:'):tensor_paths.add(line.split(':',1)[1].strip())
    write(out/'summary.json',{
        'created_at_utc':datetime.now(timezone.utc).isoformat(),'profile':identity['profile'],
        'configuration_exported':True,'folded_physics_validated':False,
        'counts':{'nodes':len(base['nodes']),'interactions':dict(Counter(i['process'] for i in base['interactions'])),
                  'unique_registry_keys':len(dependencies),'direct_probes':len(base['direct_model_probes'])},
        'benchmark_override_checks':checks,'xml_resolution':xml,'loaded_images':images,
        'observed_tensor_reads':{x:sha(x) for x in sorted(tensor_paths)},
        'asset_resolution_note':'Tensor paths observed in baseline log. GRV98LO uses GENIE/data/evgen/pdfs/GRV98lo_patched.LHgrid in audited source; particle catalogue candidates are hashed, but file-open tracing is not implemented.',
        'graph_scope':'Generated interactions and their list generators, cross-section registry edges, explicit FermiMover/LocalFGM/helicity probes. Event final-state modules and alternate hybrid branches are declarations only; configured graph is not an execution trace.',
        'legacy_q2_min':base['legacy_q2_min'],'service_q2_min':args.em_q2_min,
        'source_identity':{name:subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
                           for name,path in [('genie',genie),('genie_diff_scanner',ROOT)]},
        'probe_contract':'Direct XSec, not Integral or scanner fold. Skip generic kinematics checks only; retain process checks, model cuts and native nuclear multiplicity/scales. Do not set assume-free-nucleon, which bypasses the DIS scale in this GENIE implementation. Beam four-vector explicitly populated in each interaction. QE/MEC coordinate is Eprime, Tl=Eprime-me,costheta=0.96; RES/DIS coordinate is W,Q2=0.3 with consistent x,y for a stationary nucleon. Units nb per native coordinate pair.',
    })
    print('Completed runtime audit: eight override checks passed; folded physics remains unvalidated.',flush=True)

if __name__=='__main__':main()
