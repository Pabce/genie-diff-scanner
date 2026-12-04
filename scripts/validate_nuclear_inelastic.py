#!/usr/bin/env python3
"""Checkpointed scanner/component validation of the C12 nuclear RES/DIS fold."""
import argparse,csv,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_c12,inelastic_bound,dis_join,res_em
from genie_diff_scanner.models.inelastic_parameters import replace
from genie_diff_scanner.observables import inelastic_c12 as fold
from genie_diff_scanner.assets.grv98 import load
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from validation_progress import progress
ROOT=Path(__file__).resolve().parents[1]
jax.config.update('jax_compilation_cache_dir',str(ROOT/'out/jax-cache'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path)
    ap.add_argument('--stage',choices=['values','derivatives','all'],default='all')
    args=ap.parse_args()
    if any(os.environ.get(k) for k in ['GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE']):ap.error('Unset runtime overrides')
    genie=Path(os.environ['GENIE']);scanner=Path('/Users/pbarham/opt/genie-xsec-scan');binary=ROOT/'out/reference/nuclear_inelastic'
    asset=genie/'data/evgen/pdfs/GRV98lo_patched.LHgrid';grid=load(asset);p=fold.Parameters()
    native=list((genie/'config').rglob('*.xml'))+list((genie/'lib').glob('*.dylib'))+[asset,genie/'data/evgen/catalogues/pdg/genie_pdg_table.txt']
    native+=list((scanner/'src').rglob('*.*'))
    for path in ['src/Physics/NuclearState','src/Physics/DeepInelastic/XSection','src/Framework/Interaction','src/Framework/Utils']:
        native+=list((genie/path).glob('*.cxx'))
    native+=list((genie/'data/evgen/hadron_tensors/crpa_susav2').glob('SuSAv2_1000060120*EM*.dat'))
    identity={'sources':{str(x.relative_to(ROOT)):sha(x) for x in list((ROOT/'src').rglob('*.py'))+[Path(__file__),ROOT/'scripts/validation_progress.py',ROOT/'reference/nuclear_inelastic.cxx',ROOT/'uv.lock']},
              'native':{str(x):sha(x) for x in native},'binary':sha(binary),'build':json.loads((ROOT/'out/reference/nuclear-build-command.json').read_text()),
              'tune':'G21_11a_00_000','target':1000060120,'probe':11,'q2_min':.02,'shape_norm':'off','fold_normalization':'event (no extra RES/DIS state renormalization)',
              'units':'nb/(GeV unit cosine), per nucleus','jax':jax.__version__,'x64':True,
              'scanner_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=scanner,text=True).strip(),
              'genie_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=genie,text=True).strip()}
    out=args.output.resolve()
    if out.exists():
        if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Use fresh output or exact matching --resume')
    else:out.mkdir(parents=True);write(out/'identity.json',identity)
    seed=args.reuse_native_from
    if seed:
        old=json.loads((seed/'identity.json').read_text())
        for key in ['native','binary','tune','q2_min']:
            if old[key]!=identity[key]:raise RuntimeError('Native reuse identity mismatch: '+key)
    def execute(label,mode,rows=None,overrides=None,scan_args=None):
        dest=out/(label+('.csv' if scan_args else '.jsonl'));receipt=out/(label+'.receipt.json');inp=out/(label+'.txt')
        if scan_args:
            payload={'mode':mode,'args':scan_args};cmd=[str(binary),mode]+scan_args+['--output',str(dest)]
        else:
            data=''.join(' '.join(format(float(v),'.17g') for v in row)+'\n' for row in rows)
            payload={'mode':mode,'input_sha256':hashlib.sha256(data.encode()).hexdigest(),'overrides':overrides or {}}
            inp.write_text(data);cmd=[str(binary),mode,str(inp),str(dest)]+[k+'='+format(v,'.17g') for k,v in (overrides or {}).items()]
        if seed and not receipt.exists() and (seed/receipt.name).exists():
            saved=json.loads((seed/receipt.name).read_text())
            if saved['request']!=payload or saved['output_sha256']!=sha(seed/dest.name):raise RuntimeError('Native batch reuse mismatch')
            shutil.copyfile(seed/dest.name,dest);write(receipt,saved)
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            if saved['request']!=payload or saved['output_sha256']!=sha(dest):raise RuntimeError('Invalid receipt')
            print('Reusing '+label,flush=True)
        else:
            if dest.exists():raise RuntimeError('Unreceipted partial native output: '+str(dest))
            print('Scanner '+label,flush=True);t=time.monotonic()
            with (out/(label+'.log')).open('w') as log:
                proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                while True:
                    try:code=proc.wait(timeout=15);break
                    except subprocess.TimeoutExpired:print(f'{label}: {time.monotonic()-t:.0f}s, partial output retained',flush=True)
            if code:raise RuntimeError(label+' failed')
            write(receipt,{'request':payload,'command':cmd,'output_sha256':sha(dest),'seconds':time.monotonic()-t})
        if scan_args:
            records=list(csv.DictReader(x for x in dest.read_text().splitlines() if not x.startswith('#')))
            if any(x['status']!='ok' for x in records):raise RuntimeError('Required scanner component failed')
            sums={k:sum(float(x['value']) for x in records if x['component'].split(':')[0]==k) for k in ['QES','MEC','RES','DIS','total']}
            return sums
        records=[json.loads(x) for x in dest.read_text().splitlines()]
        write(out/'metadata.json',records[0]);return records[1:]
    pp=p
    nominal_rules=fold.rules(2,6,6);refined_rules=fold.rules(4,10,8)
    predict=jax.jit(fold.integral,static_argnames=('join_mode',))
    if args.stage in ['values','all']:
        rng=np.random.default_rng(8302);states=[]
        for e,ep,c in [(2.222,1.2,.9),(.56,.30,.809016994375),(2.222,1.1,.9),(4.,2.,.92),(2.222,1.8,.9),(2.222,2.1,.999)]:
            for _ in range(12):
                v=rng.normal(size=3);v*=rng.uniform(.01,.28)/np.linalg.norm(v)
                for n in (0,1):states.append([e,ep,c,*v,n])
        ov={'RES-Mv':.91,'RES-Omega':1.14,'Wcut':1.76,'NRB-EM-XSecScale':1.12,'BY-A':.56,'BY-CsD':.67,'DIS-HMultWgt-vp-EM-m2':.13}
        state_reports=[]
        for mode in ['direct','scanner_cached']:
            for label,overrides in [('nominal',{}),('varied',ov)]:
                pp=p
                for k,v in overrides.items():pp=replace(pp,k,v)
                refs=execute('states-'+mode+'-'+label,'states'+('-cached' if mode=='scanner_cached' else ''),states,overrides)
                norms=res_em.normalizations(pp.res,pp.common,gauss_legendre(256))
                def one(row):
                    n=row[-1]==1;join=dis_join.build(pp.dis,pp.common,n) if mode=='scanner_cached' else None
                    return inelastic_bound.state(grid,pp,pp.nuclear,pp.nuclear_dis,*row[:3],row[3:6],n,norms,join)
                vals=np.asarray(jax.jit(jax.vmap(one))(jnp.asarray(states)));ref=np.array([[r['res'],r['dis']] for r in refs])
                np.testing.assert_allclose(vals,ref,rtol=3e-7,atol=2e-7)
                report={'mode':mode,'parameters':label,'points':len(states),'max_abs':np.max(abs(vals-ref)).item(),
                        'max_relative_nonzero':np.max(abs((vals-ref)[ref!=0]/ref[ref!=0])).item()}
                state_reports.append(report);write(out/'states-summary.json',state_reports)
                print('Bound-state agreement',report,flush=True)
        # Independently sample native radial density and histogram probabilities.
        rows=[[r,m] for r in [0.,.46,1.1,2.5,5.5,8.] for m in [.0005,.0015,.0375,.1195,.2195,.2695,.35]]
        refs=execute('measure','measure',rows)
        for row,ref in zip(rows,refs):
            r,m=row;rho=float(nuclear_c12.rho(p.nuclear,r));kf=float(nuclear_c12.fermi_momentum(p.nuclear,r))
            i=np.arange(1000);fill=i/999;h=np.where(fill<=kf,fill**2,0.);h[-1]=0;h=h/h.sum() if h.sum() else h
            expected=h[min(int(m*1000),999)]
            np.testing.assert_allclose([rho,expected],[ref['rho'],ref['prob']],rtol=1e-12,atol=1e-15)
        write(out/'measure-summary.json',{'points':len(rows),'status':'passed'})
        points=[(.56,.30,.809016994375),(2.222,1.8,.9),(2.222,1.5,.9),(2.222,1.2,.9),(2.222,1.1,.9),(2.222,.7,.9),(4.,2.,.92),(2.222,2.1,.999)]
        reports=[]
        for i,point in enumerate(points):
            for mode in ['scanner_cached','direct']:
                tag=f'point-{i}-{mode}';checkpoint=out/(tag+'-comparison.json')
                if checkpoint.exists():reports.append(json.loads(checkpoint.read_text()));continue
                e,ep,c=point
                base=['--mode','tune','--tune','G21_11a_00_000','--event-generator-list','EM','--probe','11','--target','1000060120','--observable','d2','--diff','Eprime,costheta_l','--fixed',f'E={e:.17g}','--fixed',f'Eprime={ep:.17g}','--fixed',f'costheta_l={c:.17g}','--fold','auto','--components','--strict','--xsec-unit','nb','--em-q2-min','.02','--shape-norm','off']
                refs=[]
                for label,ns,nr,np_ in [('coarse',8192,24,128),('fine',65536,192,1024)]:
                    opts=base+['--initial-state-fold-samples',str(ns),'--initial-state-fold-nr',str(nr),'--initial-state-fold-np',str(np_)]
                    refs.append(execute(tag+'-'+label,'scan' if mode=='scanner_cached' else 'scan-direct',scan_args=opts))
                t=time.monotonic();a=np.asarray(predict(grid,p,*point,nominal_rules,mode));b=np.asarray(predict(grid,p,*point,refined_rules,mode))
                np.testing.assert_allclose(a,b,rtol=2e-4,atol=2e-5)
                native=np.array([refs[1]['RES'],refs[1]['DIS']]);low=np.array([refs[0]['RES'],refs[0]['DIS']])
                if np.any(abs(b-native)>2e-4+.005*abs(native)):
                    opts=base+['--initial-state-fold-samples','524288','--initial-state-fold-nr','768','--initial-state-fold-np','2048']
                    tighter=execute(tag+'-refined','scan' if mode=='scanner_cached' else 'scan-direct',scan_args=opts)
                    low=native;refs[1]=tighter;native=np.array([tighter['RES'],tighter['DIS']])
                # Explicit pilot budget, not a fit/data uncertainty claim. The
                # scanner's Halton/midpoint error is reported independently.
                np.testing.assert_allclose(b,native,rtol=5e-3,atol=2e-4)
                report={'point':list(point),'join_mode':mode,'jax':b.tolist(),'jax_refinement':abs(a-b).tolist(),
                        'scanner_components':refs[1],'scanner_refinement':abs(native-low).tolist(),
                        'relative_difference':(abs(b-native)/np.maximum(abs(native),1e-30)).tolist(),'jax_seconds_including_compile':time.monotonic()-t}
                write(checkpoint,report);reports.append(report);write(out/'fold-summary.json',reports)
                print('Accepted separate components',tag,b,flush=True)
        write(out/'values-complete.json',{'states':state_reports,'folded_point_modes':len(reports),'relative_scanner_budget':.005})
    if args.stage in ['derivatives','all']:
        from jax.flatten_util import ravel_pytree
        pg=p._replace(dis=p.dis._replace(pdf_q2_min=.9));theta,unpack=ravel_pytree(pg)
        point=(2.222,1.1,.9)
        report=json.loads((out/'direction-checks.json').read_text()) if (out/'direction-checks.json').exists() else []
        # Broad parameter directions include every explicit continuous input.
        scales=np.maximum(np.abs(np.asarray(theta)),.1)
        rng=np.random.default_rng(31);directions=rng.normal(size=(4,len(theta)))*scales/np.sqrt(len(theta))
        for mode in ['scanner_cached','direct']:
            print('Compiling full parameter Jacobian '+mode,flush=True)
            def fn(t,r):return fold.integral(grid,unpack(t),*point,r,mode)
            value=jax.jit(fn);jac=jax.jit(jax.jacrev(fn))
            checkpoint=out/('jacobian-'+mode+'.json')
            if checkpoint.exists():saved=json.loads(checkpoint.read_text());ga=np.array(saved['coarse']);gb=np.array(saved['refined'])
            else:
                with progress('Coarse full Jacobian '+mode):ga=np.asarray(jac(theta,nominal_rules))
                print('Coarse Jacobian finished '+mode,flush=True)
                with progress('Refined full Jacobian '+mode):gb=np.asarray(jac(theta,refined_rules))
                write(checkpoint,{'coarse':ga.tolist(),'refined':gb.tolist(),'parameters':int(len(theta))})
            np.testing.assert_allclose(ga,gb,rtol=3e-4,atol=3e-3)
            for j,d in enumerate(directions):
                for h in [1e-6,3e-7]:
                    saved=next((x for x in report if x['mode']==mode and x['direction']==j and x['step']==h),None)
                    if saved is not None:
                        np.testing.assert_allclose(saved['ad'],gb@d,rtol=1e-12,atol=1e-10)
                        np.testing.assert_allclose(saved['ad'],saved['fd'],rtol=3e-4,atol=3e-3)
                        print('Reusing direction derivative',mode,j,h,flush=True);continue
                    with progress(f'Direction {j} {mode}'):
                        fd=(np.asarray(value(theta+h*d,refined_rules))-np.asarray(value(theta-h*d,refined_rules)))/(2*h)
                    ad=gb@d;np.testing.assert_allclose(ad,fd,rtol=3e-4,atol=3e-3)
                    report.append({'mode':mode,'direction':j,'step':h,'ad':ad.tolist(),'fd':fd.tolist()});write(out/'direction-checks.json',report)
                    print('Direction derivative',mode,j,h,flush=True)
        # Independent native finite differences on folded smooth parameters;
        # same Halton nodes cancel sampling noise. Wcut gets separate state-
        # surface and full finite-difference checks (it changes sharp support).
        native_reports=json.loads((out/'native-gradient-checks.json').read_text()) if (out/'native-gradient-checks.json').exists() else []
        for mode in ['scanner_cached','direct']:
            for key in ['RES-Mv','RES-Omega','BY-A','NRB-EM-XSecScale']:
                from genie_diff_scanner.models.inelastic_parameters import get
                center=float(get(p,key));h=1e-4*max(center,.1);ref=[]
                for sign in [-1,1]:
                    rows=[[*point,65536,192,1024]]
                    r=execute(f'gradient-{mode}-{key}-{sign}','fold'+('-cached' if mode=='scanner_cached' else ''),rows,{key:center+sign*h})[0]
                    ref.append(np.array([r['res'],r['dis']]))
                fd=(ref[1]-ref[0])/(2*h)
                saved=next((x for x in native_reports if x['mode']==mode and x['parameter']==key and x['step']==h),None)
                if saved is not None:ad=np.array(saved['ad'])
                else:
                    with progress('Folded native comparison '+key+' '+mode):
                        ad=np.asarray(jax.jit(jax.jacfwd(lambda v:fold.integral(grid,replace(p,key,v),*point,refined_rules,mode)))(center))
                np.testing.assert_allclose(ad,fd,rtol=5e-3,atol=1e-3)
                if saved is None:native_reports.append({'mode':mode,'parameter':key,'step':h,'ad':ad.tolist(),'scanner_fd':fd.tolist()})
                write(out/'native-gradient-checks.json',native_reports)
                print('Native folded derivative accepted',mode,key,flush=True)
        write(out/'derivatives-complete.json',{'parameters':int(len(theta)),'directions':len(report),'native_gradient_checks':len(native_reports)})


if __name__=='__main__':main()
