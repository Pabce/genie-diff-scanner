#!/usr/bin/env python3
"""Combine only after nuclear component gates, then verify every C12 channel."""
import argparse,json,os,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.observables import c12,inelastic_c12
from validate_nuclear_inelastic import ROOT,sha,write
from validation_progress import progress

ap=argparse.ArgumentParser();ap.add_argument('--nuclear-audit',required=True,type=Path);ap.add_argument('--surface-audit',required=True,type=Path)
ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
for path in [args.nuclear_audit/'values-complete.json',args.nuclear_audit/'derivatives-complete.json',args.surface_audit/'complete.json']:
    if not path.exists():raise RuntimeError('Required component validation missing: '+str(path))
base=json.loads((args.nuclear_audit/'identity.json').read_text())
for path,digest in base['native'].items():
    if sha(path)!=digest:raise RuntimeError('Native reference changed')
g=Path(os.environ['GENIE']);model,assets=c12.load(g/'data/evgen/hadron_tensors/crpa_susav2',g/'data/evgen/pdfs/GRV98lo_patched.LHgrid',qe_asset_policy='g21_verified_zero_tail')
identity={'sources':{str(x.relative_to(ROOT)):sha(x) for x in list((ROOT/'src').rglob('*.py'))+[Path(__file__),ROOT/'scripts/validation_progress.py']},
          'nuclear_identity':sha(args.nuclear_audit/'identity.json'),'surfaces_identity':sha(args.surface_audit/'identity.json'),
          'tensor_assets':[{'path':a.path,'sha256':a.sha256,'zero_tail_rows':a.compatibility_zero_rows} for a in assets]}
out=args.output
if out.exists():
    if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Use fresh output or exact resume')
else:out.mkdir(parents=True);write(out/'identity.json',identity)
p=c12.Parameters();r=inelastic_c12.rules(2,6,6);rr=inelastic_c12.rules(4,10,8)
fn=jax.jit(c12.density,static_argnames=('join_mode',));reports=[]
for i,row in enumerate(json.loads((args.nuclear_audit/'fold-summary.json').read_text())):
    dest=out/f'point-{i}.json'
    if dest.exists():reports.append(json.loads(dest.read_text()));continue
    print('Checking four C12 components',row['point'],row['join_mode'],flush=True)
    result=fn(model,p,*row['point'],r,rr,join_mode=row['join_mode']);value=np.asarray(result.components)
    if np.any(~np.isin(np.asarray(result.statuses),[0,1])):raise RuntimeError('Component value failed: '+str(result.statuses))
    ref=np.array([row['scanner_components'][k] for k in ['QES','MEC','RES','DIS']])
    # Tensor components keep their much tighter independent budget.
    np.testing.assert_allclose(value[:2],ref[:2],rtol=3e-7,atol=2e-7)
    np.testing.assert_allclose(value[2:],ref[2:],rtol=.005,atol=2e-4)
    np.testing.assert_allclose(float(result.total),row['scanner_components']['total'],rtol=.005,atol=2e-4)
    report={'point':row['point'],'join_mode':row['join_mode'],'channels':c12.CHANNELS,'components':value.tolist(),'scanner':ref.tolist(),
            'statuses':result.statuses.tolist(),'quadrature_error':result.errors.tolist(),'total':float(result.total),'scanner_total':row['scanner_components']['total']}
    write(dest,report);reports.append(report);write(out/'points.json',reports)
# Check the eight-parameter interface at the joining point, including scale
# identities and zeros in every unrelated component. Native nontrivial shape
# derivative and all-input nuclear checks are prerequisite artifacts above.
dest=out/'initial-fit-jacobian.json'
if not dest.exists():
    print('Checking complete initial-fit Jacobian (first compilation can take minutes)',flush=True)
    start=time.monotonic();fn=jax.jit(c12.value_and_jacobian,static_argnames=('parameter_names','join_mode'))
    with progress('Complete C12 fit Jacobian'):
        result=fn(model,p,2.222,1.1,.9,r,rr,parameter_names=c12.INITIAL_FIT)
        matrix=np.asarray(result.jacobian);value=np.asarray(result.prediction.components)
    if np.any(np.asarray(result.prediction.statuses)!=0):raise RuntimeError('Fit Jacobian did not pass')
    for channel,name in [('QE','QEL-EM-XSecScale'),('MEC','MEC-EM-XSecScale'),('RES','RES-EM-XSecScale'),('DIS','DIS-EM-XSecScale')]:
        expected=np.zeros(4);expected[c12.CHANNELS.index(channel)]=value[c12.CHANNELS.index(channel)]
        np.testing.assert_allclose(matrix[:,c12.INITIAL_FIT.index(name)],expected,rtol=2e-10,atol=1e-8)
    write(dest,{'channels':c12.CHANNELS,'parameters':c12.INITIAL_FIT,'jacobian':matrix.tolist(),'components':value.tolist(),
                'statuses':result.prediction.statuses.tolist(),'refinement_error':result.gradient_error.tolist(),'seconds_including_compile':time.monotonic()-start})
write(out/'complete.json',{'point_modes':len(reports),'channels':c12.CHANNELS,'initial_fit_parameters':len(c12.INITIAL_FIT),'status':'passed'})
