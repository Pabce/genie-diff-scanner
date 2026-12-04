#!/usr/bin/env python3
"""Source-locked Patton native differential/projection checks with atomic resume."""
import argparse,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import cevns as c
from genie_diff_scanner.models.nuclear_general import Target
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path);args=ap.parse_args()
    if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset ambient native overrides')
    genie=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'));binary=ROOT/'out/reference/cevns'
    native=list((genie/'config').rglob('*.xml'))+list((genie/'lib').glob('*.dylib'))+[genie/'data/evgen/catalogues/pdg/genie_pdg_table.txt']
    for folder in ('src/Physics/Coherent/XSection','src/Physics/NuclearState','src/Framework/Interaction'):
        native+=list((genie/folder).glob('*.cxx'))+list((genie/folder).glob('*.h'))
    native += [genie/'src/Framework/Utils/KineUtils.cxx',genie/'src/Framework/Conventions/Constants.h',genie/'src/Framework/Conventions/Units.h',genie/'src/Physics/XSectionIntegration/GSLXSecFunc.cxx']
    sources=[ROOT/'src/genie_diff_scanner/models/cevns.py',ROOT/'src/genie_diff_scanner/models/nuclear_general.py',ROOT/'reference/cevns.cxx',Path(__file__),ROOT/'uv.lock']
    identity={'genie_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=genie,text=True).strip(),'native':{str(p):sha(p) for p in native},'sources':{str(p.relative_to(ROOT)):sha(p) for p in sources},'binary':sha(binary),'build':json.loads((ROOT/'out/reference/cevns-build-command.json').read_text()),'tune_bootstrap':'G21_11a_00_000','model':'genie::PattonCEvNSPXSec/Default direct fixture, not tune dispatch','profiles':{'tight':{'moment_abs_tol':1e-12,'moment_rel_tol':1e-10,'projected_total_abs_tol_GeV^-2':1e-28,'projected_total_rel_tol':1e-10},'default':'native configured defaults retained only for discrepancy audit'},'units':{'dq2':'GeV^-4','dta':'GeV^-3','total':'GeV^-2'},'numerics':{'moment_order':512,'q2_order':64,'strong_moment_order':1024,'strong_q2_order':128},'gates':{'native_moment_relative':2e-9,'native_differential_relative':2e-8,'native_projection_relative':2e-8,'gradient_relative_scaled':2e-6},'jax':jax.__version__,'x64':True}
    if identity['genie_commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':ap.error('Unexpected GENIE commit')
    out=args.output.resolve()
    if out.exists():
        if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Use fresh output or matching --resume')
    else:out.mkdir(parents=True);write(out/'identity.json',identity)
    seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
    if seed:
        previous=json.loads((seed/'identity.json').read_text())
        for key in ('native','binary','build','tune_bootstrap','profiles'):
            if previous[key]!=identity[key]:ap.error('Native reuse identity mismatch: '+key)
    started=time.monotonic();counter=0
    rows=[(probe,.03,.2*4*.03**2,False) for probe in (12,-12,14,-14,16,-16)]
    rows += [(14,e,f*4*e*e,f==.2) for e in (.01,.03,.2) for f in (.0,.2,.99,1.,1.01,10.)]
    text=''.join(f'{p} {e:.17g} {q:.17g} {int(t)}\n' for p,e,q,t in rows)
    def native_run(label,a,z,upper=10.,theta=.49,profile='tight'):
        nonlocal counter
        case={'a':a,'z':z,'upper':upper,'theta':theta,'profile':profile,'input_sha256':hashlib.sha256(text.encode()).hexdigest()}
        inp=out/(label+'.txt');dest=out/(label+'.json');receipt=out/(label+'.receipt.json');log=out/(label+'.log')
        if seed and not receipt.exists() and (seed/receipt.name).exists():
            old=json.loads((seed/receipt.name).read_text())
            if old['case']!=case or old['sha256']!=sha(seed/dest.name):raise RuntimeError('Native reuse case/hash mismatch: '+label)
            if any(sha(path)!=digest for path,digest in old['loaded_images'].items()):raise RuntimeError('Native runtime image changed: '+label)
            for file in (dest,inp,log):shutil.copyfile(seed/file.name,file)
            write(receipt,dict(old,reused_from=str(seed)))
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old['case']!=case or old['sha256']!=sha(dest):raise RuntimeError('Checkpoint mismatch: '+label)
            if any(sha(path)!=digest for path,digest in old['loaded_images'].items()):raise RuntimeError('Native runtime image changed: '+label)
        else:
            if dest.exists():raise RuntimeError('Unreceipted output preserved: '+str(dest))
            inp.write_text(text);cmd=[str(binary),str(a),str(z),str(upper),str(theta),profile,str(inp),str(dest)]
            env=dict(os.environ,GENIE=str(genie),DYLD_PRINT_LIBRARIES='1');start=time.monotonic()
            with log.open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=60)
            loaded=[]
            for line in log.read_text().splitlines():
                if line.startswith('dyld[') and ' /' in line:
                    path=Path(line[line.find(' /')+1:].strip())
                    if path.is_file():loaded.append(path)
            write(receipt,{'case':case,'command':cmd,'sha256':sha(dest),'seconds':time.monotonic()-start,'loaded_images':{str(p):sha(p) for p in set(loaded)}})
        counter+=1;print(f'Native configuration {counter}: {label} ({len(rows)} points)',flush=True)
        return json.loads(dest.read_text())
    mr=gauss_legendre(512);qr=gauss_legendre(64);mr2=gauss_legendre(1024);qr2=gauss_legendre(128)
    def params(r,upper):return c.Parameters(upper_multiplier=upper,gf=r['gf'],hbarc=r['hbarc'],radius_coefficient=r['radius_coefficient'])
    qualified=[];native_total_differences=[];nominal_differences=[];point_count=0
    for a,z in ((4,2),(12,6),(40,18),(208,82)):
        t=Target(a,z)
        for upper in (10.,.2):
            r=native_run(f'tight-{a}-{upper}',a,z,upper);p=params(r,upper)
            moments=np.asarray(c.density_moments(p,t,mr));me=float(np.max(np.abs(moments/np.asarray(r['moments'])-1)))
            if me>2e-9:raise AssertionError(('moments',a,upper,me))
            point_errors=[];total_errors=[]
            for row in r['points']:
                e,q=row['energy'],row['q2'];point_count+=1
                for coord,key in [('TA','dta'),('Q2','dq2')]:
                    value=float(c.differential(p,t,r['mass'],e,q,mr,coordinate=coord,probe_pdg=row['probe']).total)
                    error=abs(value-row[key])/max(abs(row[key]),1e-28);point_errors.append(error)
                    if error>2e-8:raise AssertionError(('value',a,upper,coord,e,q,error,value,row[key]))
                if 'total' in row:
                    value=float(c.integral(p,t,r['mass'],e,mr,qr).total)
                    strong=float(c.integral(p,t,r['mass'],e,mr2,qr2).total)
                    error=abs(value/row['projection_total']-1);refine=abs(value/strong-1)
                    total_errors.append(error)
                    native_total_differences.append({'a':a,'upper':upper,'energy':e,'native_Integral':row['total'],'native_converged_projection':row['projection_total'],'relative_difference':row['total']/row['projection_total']-1})
                    if error>2e-8 or refine>2e-9:raise AssertionError(('projection',a,upper,e,error,refine))
            qualified.append({'a':a,'z':z,'upper':upper,'moment_relative_error':me,'max_point_relative_error':max(point_errors),'max_projection_relative_error':max(total_errors)})
        default=native_run(f'default-{a}',a,z,profile='default');tight=json.loads((out/f'tight-{a}-10.0.json').read_text())
        nominal_differences.append({'a':a,'moment_relative_differences':[x/y-1 for x,y in zip(default['moments'],tight['moments'])],'max_point_relative_difference':max(abs(x['dq2']/y['dq2']-1) for x,y in zip(default['points'],tight['points']) if y['dq2']>1e-28)})
    # The native Weinberg read is proven inactive by independent overrides.
    a,z=40,18;r=native_run('theta-low',a,z,.2,.1);s=native_run('theta-high',a,z,.2,1.0)
    if r['points']!=s['points']:raise AssertionError('WeinbergAngle unexpectedly active')
    derivative_checks=[]
    for a,z in ((12,6),(40,18),(208,82)):
        t=Target(a,z);r=json.loads((out/f'tight-{a}-0.2.json').read_text());p=params(r,.2)
        f=lambda u:jnp.concatenate([jnp.array([c.differential(p._replace(upper_multiplier=u),t,r['mass'],x['energy'],x['q2'],mr).total for x in r['points']]),jnp.array([c.integral(p._replace(upper_multiplier=u),t,r['mass'],e,mr,qr).total for e in (.01,.03,.2)])])
        ad=np.asarray(jax.jacfwd(f)(.2));nominal=np.asarray(f(.2));scale=np.maximum(abs(ad),np.maximum(abs(nominal)/.2,1e-26))
        g=lambda u:c.integral(p._replace(upper_multiplier=u),t,r['mass'],.2,mr2,qr2).total
        strong=float(jax.grad(g)(.2));grad_refine=abs(ad[-1]-strong)/max(abs(strong),abs(nominal[-1])/.2)
        if grad_refine>2e-8:raise AssertionError(('gradient refinement',a,grad_refine))
        for step in (1e-4,3e-5):
            pair=[]
            for sign in (-1,1):
                rr=native_run(f'upper-fd-{a}-{step}-{sign}',a,z,.2+sign*step)
                pair.append(np.r_[[x['dq2'] for x in rr['points']],[x['projection_total'] for x in rr['points'] if 'projection_total' in x]])
            fd=(pair[1]-pair[0])/(2*step);error=float(np.max(np.abs(fd-ad)/scale))
            if error>2e-6:raise AssertionError(('native gradient',a,step,error))
            derivative_checks.append({'a':a,'parameter':'nuclear-density-moment-gsl-upper-limit','step':step,'scaled_max_error':error,'gradient_refinement_error':grad_refine,'derivative_total_E_point2':float(ad[-1])})
    result={'passed':True,'qualified_profile':'converged direct Patton model; not native-default numerical settings or tune closure','native_configurations':counter,'native_point_count':point_count,'qualified_cases':qualified,'active_xml_derivatives':derivative_checks,'WeinbergAngle':'independently native-verified inactive because Fp=0','native_default_discrepancies':nominal_differences,'native_integral_discrepancies':native_total_differences,'elapsed_seconds':time.monotonic()-started,'blockers':['Native default moment abs tolerance=1 is not a converged reference profile','Native CEvNSXSec Integral hardcodes absolute tolerance=1 in 1e-38 cm^2 units; retain discrepancy separately','Tune CEvNS dispatcher unresolved in current G18 inventory; direct model fixture only','No other coherent/diffractive family is promoted']}
    write(out/'summary.json',result);print(json.dumps({k:result[k] for k in ('passed','native_configurations','native_point_count','elapsed_seconds')}),flush=True)
if __name__=='__main__':main()
