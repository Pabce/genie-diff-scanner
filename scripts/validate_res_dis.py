#!/usr/bin/env python3
"""Checkpointed native RES/DIS values, parameter derivatives and W integrals."""
import argparse, hashlib, json, os, subprocess, time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets.grv98 import load, diagonal_crossings
from genie_diff_scanner.models import res_em,dis_em
from genie_diff_scanner.models.inelastic_parameters import BINDINGS,get,replace
from genie_diff_scanner.observables.inelastic_w import Parameters,integral
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def native_nodes(grid,p,e,q,neutron,lo,hi,n):
    """Independent scalar/NumPy partitions, including ROOT triangle diagonals."""
    c=p.common;m=c.neutron_mass if neutron else c.proton_mass
    s=m*m+2*m*e+c.electron_mass**2;k=s*(q+c.electron_mass**2)/(m*e)
    top=min(np.sqrt(max(s+c.electron_mass**2-(k*k+4*s*c.electron_mass**2)/(2*k),0)),np.sqrt(s)-c.electron_mass-1e-6)
    qpdf=max(q,p.dis.pdf_q2_min);qpdf=.80001 if qpdf<=.8 else min(qpdf,float(grid.q2[-1]))
    xs=np.asarray(grid.x);qs=np.asarray(grid.q2);j=np.clip(np.searchsorted(qs,qpdf,side='right')-1,0,len(qs)-2)
    v=np.log(qpdf/qs[j])/np.log(qs[j+1]/qs[j]);f=np.where(np.asarray(grid.diagonals)[:,j],v,1-v)
    knots=np.r_[xs,np.exp(np.log(xs[:-1])+f*np.log(xs[1:]/xs[:-1]))]
    roots=[]
    for x in knots:
        y=2*(q+p.dis.b)/x-2*p.dis.a
        if y>0:
            d=(y*y-4*c.proton_mass**2*q)/(2*y);w2=d+m*m-q
            if w2>0:roots.append(np.sqrt(w2))
    caps=np.asarray(p.res.masses)+np.minimum(np.asarray(p.res.nwidths)[res_em.INDEX,],p.res.nwidths[1])*np.asarray(p.res.widths)
    edges=np.unique(np.clip(np.r_[lo,hi,c.wcut,c.neutron_mass+2e-6,c.neutron_mass+c.charged_pion_mass+.001,top,
                                  (c.neutron_mass+c.proton_mass)/2+c.neutral_pion_mass,
                                  caps,c.neutron_mass+np.arange(1,18)*c.charged_pion_mass,roots],lo,hi))
    xx,ww=np.polynomial.legendre.leggauss(n);xx=(xx+1)/2;ww=ww/2
    nodes=[];weights=[]
    for a,b in zip(edges[:-1],edges[1:]):
        nodes.extend([[e,w,q] for w in a+(b-a)*xx]);weights.extend((b-a)*ww)
    return np.array(nodes),np.array(weights)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path)
    args=ap.parse_args()
    if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset ambient XML/PDG overrides')
    genie=Path(os.environ['GENIE']);asset=genie/'data/evgen/pdfs/GRV98lo_patched.LHgrid';grid=load(asset)
    binary=ROOT/'out/reference/res_dis';out=args.output.resolve()
    sources=list((ROOT/'src').rglob('*.py'))+list((ROOT/'src').rglob('*.json'))+[Path(__file__),ROOT/'reference/res_dis.cxx',ROOT/'reference/grv_topology.cxx',ROOT/'reference/res_norm.cxx',ROOT/'reference/export_genie_runtime.cxx',ROOT/'uv.lock']
    native=list((genie/'config').rglob('*.xml'))+list((genie/'lib').glob('*.dylib'))+[asset,genie/'data/evgen/catalogues/pdg/genie_pdg_table.txt']
    for folder in ('src/Physics/Resonance/XSection','src/Physics/DeepInelastic/XSection','src/Physics/PartonDistributions','src/Physics/Hadronization'):
        native.extend((genie/folder).glob('*.cxx'))
    native.extend(genie/x for x in ['src/Framework/Utils/BWFunc.cxx','src/Framework/Utils/KineUtils.cxx','src/Framework/ParticleData/BaryonResUtils.cxx','src/Framework/Conventions/Constants.h','src/Framework/Numerical/Interpolator2D.cxx'])
    rootlib=Path(subprocess.check_output(['root-config','--libdir'],text=True).strip())
    native.extend(rootlib/x for x in ['libHist.so','libMathCore.so'])
    identity={'sources':{str(p.relative_to(ROOT)):sha(p) for p in sources},'binary':sha(binary),'norm_binary':sha(ROOT/'out/reference/res_norm'),'native':{str(p):sha(p) for p in native},'tune':'G21_11a_00_000','cut':.02,'no_nuclear_correction':True,'cache':False,'jax':jax.__version__,'x64':True,'build':json.loads((ROOT/'out/reference/res-dis-build-command.json').read_text())}
    if out.exists():
        if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Use fresh output or matching --resume')
    else:out.mkdir(parents=True);write(out/'identity.json',identity)
    seed=args.reuse_native_from
    if seed:
        old=json.loads((seed/'identity.json').read_text())
        for key in ('binary','native','tune','cut'):
            if old[key]!=identity[key]:raise RuntimeError('Native seed identity mismatch: '+key)
    def native_call(label,rows,overrides=None):
        import shutil
        overrides=overrides or {};inp=out/(label+'.txt');dest=out/(label+'.jsonl');receipt=out/(label+'.receipt.json')
        data=''.join(' '.join(format(float(v),'.17g') for v in row)+'\n' for row in rows);ih=hashlib.sha256(data.encode()).hexdigest()
        expected={'input_sha256':ih,'overrides':overrides}
        if seed and not receipt.exists() and (seed/receipt.name).exists():
            saved=json.loads((seed/receipt.name).read_text())
            if any(saved[k]!=v for k,v in expected.items()) or saved['output_sha256']!=sha(seed/dest.name):raise RuntimeError('Seed batch mismatch')
            shutil.copyfile(seed/dest.name,dest);write(receipt,saved)
        if receipt.exists():
            saved=json.loads(receipt.read_text());assert all(saved[k]==v for k,v in expected.items()) and saved['output_sha256']==sha(dest)
            print('Reusing '+label,flush=True)
        else:
            if dest.exists():raise RuntimeError('Unreceipted partial output '+str(dest))
            inp.write_text(data);start=time.monotonic();command=[str(binary),str(inp),str(dest)]+[k+'='+format(float(v),'.17g') for k,v in overrides.items()]
            print(f'GENIE {label}: {len(rows)} kinematic points',flush=True)
            with (out/(label+'.log')).open('w') as log:
                proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                while True:
                    try:code=proc.wait(timeout=15);break
                    except subprocess.TimeoutExpired:print(f'{label}: running {time.monotonic()-start:.0f}s; partial output preserved',flush=True)
            if code:raise RuntimeError(label+' failed')
            write(receipt,dict(expected,output_sha256=sha(dest),command=command,seconds=time.monotonic()-start))
        result=[json.loads(s) for s in dest.read_text().splitlines()]
        return result[0],np.array([r['res'] for r in result[1:]]),np.array([r['dis'] for r in result[1:]])
    def refined_norms(label,pp):
        path=out/(label+'.norm.json');log=out/(label+'.norm.log')
        command=[str(ROOT/'out/reference/res_norm')]+[format(float(v),'.17g') for v in pp.res.nwidths]
        if path.exists():
            saved=json.loads(path.read_text());assert saved['command']==command and saved['log_sha256']==sha(log)
            return np.array(saved['norms'])
        with log.open('w') as stream:subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
        rows=[x for x in log.read_text().splitlines() if x.startswith('NORMS ')]
        if len(rows)!=1:raise RuntimeError('Missing refined BW output')
        norms=np.array(json.loads(rows[0][6:]));assert np.isfinite(norms).all() and (norms>0).all()
        write(path,{'command':command,'norms':norms.tolist(),'log_sha256':sha(log)})
        return norms
    normrule=gauss_legendre(256)
    def prediction(p,row,n):
        return jnp.concatenate([res_em.density(p.res,p.common,*row,n,normrule).channels,dis_em.density(grid,p.dis,p.common,*row,n).channels])
    vector=jax.jit(jax.vmap(lambda row,p:jax.vmap(lambda n:prediction(p,row,n))(jnp.array([False,True])),in_axes=(0,None)))
    rows=np.array([[e,w,q] for e in (1.2,3.,5.) for w in (.95,1.07,1.075,1.081,1.15,1.23,1.45,1.61,1.699,1.701,1.91,2.15,2.4) for q in (.015,.027,.17,.43,1.17,2.3)])
    p=Parameters();reports={}
    for label,ov in [('nominal',{}),('varied',{'Wcut':2.3,'RES-Mv':.91,'RES-Omega':1.14,'RES-EM-XSecScale':1.12,'DIS-EM-XSecScale':.93,'NRB-EM-XSecScale':1.15,'BY-A':.57,'BY-CsD':.68,'KNO-Alpha-vn':-.16,'DIS-HMultWgt-vp-EM-m2':.17})]:
        pp=p
        for k,v in ov.items():pp=replace(pp,k,v)
        metadata,rr,dd=native_call('points-'+label,rows,ov);ref=np.concatenate([rr,dd[:,:,None]],axis=-1);val=np.asarray(vector(rows,pp))
        np.testing.assert_allclose(val,ref,rtol=3e-7,atol=1e-8)
        nonzero=ref!=0;reports[label]={'points':len(rows),'channel_values':int(ref.size),'zeros':int((~nonzero).sum()),'max_relative_error_nonzero':float(np.max(np.abs((val-ref)[nonzero]/ref[nonzero]))),'max_absolute_error':float(np.max(abs(val-ref)))}
        write(out/(label+'-points-summary.json'),reports[label])
        if label=='nominal':write(out/'metadata.json',metadata)
    centers=np.array([[3.,1.61,.37],[5.,2.15,1.17],[3.,1.23,.023]])
    # PDF floor is moved away from the native 0.8 discontinuity only for this
    # full-parameter derivative test; nominal predictions above remain native.
    pg=replace(p,'PDF-Q2min',.9)
    keys=list(BINDINGS)
    theta=jnp.array([get(pg,k) for k in keys])
    def unpack(theta):
        pp=pg
        for k,v in zip(keys,theta):pp=replace(pp,k,v)
        return pp
    jac=np.asarray(jax.jit(jax.jacfwd(lambda t:vector(centers,unpack(t))))(theta))
    fd_reports=[]
    for i,key in enumerate(keys):
        for h in (1e-4,3e-5):
            h=h*max(abs(float(theta[i])),.1);pairs=[];raw_pairs=[]
            for sign in (1,-1):
                ov={'PDF-Q2min':.9,key:float(theta[i])+sign*h}
                label=f'fd-{i}-{h:.8g}-{sign}'
                metadata,rr,dd=native_call(label,centers,ov)
                raw_pairs.append(np.concatenate([rr,dd[:,:,None]],axis=-1))
                if key.startswith('MaxNWidth'):
                    # Remove only the known native numerical BW norm and apply
                    # an independently converged integral of the same native BW.
                    pp=replace(pg,key,float(theta[i])+sign*h)
                    norms=refined_norms(label,pp)
                    cached=np.array([r['norm'] for r in metadata['resonances']])
                    rr=rr*cached[None,None,:]/norms[None,None,:]
                pairs.append(np.concatenate([rr,dd[:,:,None]],axis=-1))
            fd=(pairs[0]-pairs[1])/(2*h);ad=jac[:,:,:,i]
            np.testing.assert_allclose(ad,fd,rtol=4e-4,atol=3e-5)
            fd_reports.append({'parameter':key,'step':h,'normalization_reference':'adaptive_native_BW' if key.startswith('MaxNWidth') else 'unmodified_native','raw_native_max_absolute_error':float(np.max(abs(ad-(raw_pairs[0]-raw_pairs[1])/(2*h)))),'max_absolute_error':float(np.max(abs(ad-fd))),'jax':ad.tolist(),'native_fd':fd.tolist()})
            write(out/'point-gradient-checks.json',fd_reports)
    # Moving Wcut checks on the native profile; PDF floor is held fixed.
    e,q,lo,hi=4.,.43,1.12,2.18
    bin_reports=[]
    for neutron in (False,True):
        for order in (16,32):
            nodes,weights=native_nodes(grid,p,e,q,neutron,lo,hi,order)
            _,rr,dd=native_call(f'bin-{int(neutron)}-{order}',nodes)
            ref=np.array([weights@rr[:,int(neutron),:].sum(axis=1),weights@dd[:,int(neutron)]])
            rule=gauss_legendre(order)
            fn=jax.jit(lambda pp:integral(grid,pp,e,q,neutron,lo,hi,rule,normrule))
            val=np.array(fn(p));np.testing.assert_allclose(val,ref,rtol=1e-7,atol=2e-6)
            gd=np.array(jax.jacfwd(lambda cut:fn(replace(p,'Wcut',cut)))(p.common.wcut))
            fdrows=[]
            if order==32:
                for h in (1e-4,3e-5):
                    vv=[]
                    for sign in (1,-1):
                        pp=replace(p,'Wcut',p.common.wcut+sign*h)
                        ns,ws=native_nodes(grid,pp,e,q,neutron,lo,hi,order)
                        _,r0,d0=native_call(f'bin-cut-{int(neutron)}-{h}-{sign}',ns,{'Wcut':pp.common.wcut})
                        vv.append(np.array([ws@r0[:,int(neutron),:].sum(axis=1),ws@d0[:,int(neutron)]]))
                    fd=(vv[0]-vv[1])/(2*h);np.testing.assert_allclose(gd,fd,rtol=2e-5,atol=2e-5)
                    fdrows.append({'step':h,'native_fd':fd.tolist()})
            bin_reports.append({'neutron':neutron,'order':order,'native':ref.tolist(),'jax':val.tolist(),'wcut_gradient':gd.tolist(),'finite_differences':fdrows})
            write(out/'bin-checks.json',bin_reports)
    for n in range(2):
        a,b=bin_reports[n*2:n*2+2]
        np.testing.assert_allclose(a['jax'],b['jax'],rtol=1e-8,atol=1e-7)
        np.testing.assert_allclose(a['wcut_gradient'],b['wcut_gradient'],rtol=1e-7,atol=1e-6)
    # All explicit leaves (including masses, widths and constants): compare
    # differentiation with finite differences of independently re-evaluated
    # integrals, at a smooth PDF floor and with value/gradient refinement.
    from jax.flatten_util import ravel_pytree
    from genie_diff_scanner.observables.inelastic_w import checked_integral
    pg=replace(p,'PDF-Q2min',.9)
    print('Checking all explicit integral inputs and quadrature refinement',flush=True)
    checked=jax.jit(checked_integral)(grid,pg,e,q,False,lo,hi,gauss_legendre(32),gauss_legendre(64),gauss_legendre(128),gauss_legendre(256))
    if int(checked.status)!=0:raise RuntimeError('Full integral derivative refinement failed')
    flat,unravel=ravel_pytree(pg)
    f=jax.jit(lambda t:integral(grid,unravel(t),e,q,False,lo,hi,gauss_legendre(32),normrule))
    ad=np.array(jax.jit(jax.jacfwd(f))(flat));all_checks=[]
    paths=[jax.tree_util.keystr(path) for path,_ in jax.tree_util.tree_flatten_with_path(pg)[0]]
    for i in range(len(flat)):
        for fraction in (1e-5,3e-6):
            h=fraction*max(abs(float(flat[i])),.01)
            fd=np.array((f(flat.at[i].add(h))-f(flat.at[i].add(-h)))/(2*h))
            np.testing.assert_allclose(ad[:,i],fd,rtol=3e-4,atol=5e-5)
            all_checks.append({'parameter':paths[i],'step':h,'jax':ad[:,i].tolist(),'finite_difference':fd.tolist()})
        if (i+1)%20==0:print(f'Checked {i+1}/{len(flat)} explicit integral inputs',flush=True)
        write(out/'all-input-gradient-checks.json',all_checks)
    write(out/'summary.json',{'accepted':True,'points':reports,'gradient_parameters':len(keys),'gradient_checks':len(fd_reports),'explicit_input_count':len(flat),'explicit_input_checks':len(all_checks),'bins':bin_reports,'limitations':['Elementary p/n only; no nuclear fold','Native PDF floor derivative undefined at 0.8; gradient tests use 0.9','RES normalization is recomputed quadrature, not native cached Simpson approximation']})
    print('Accepted RES/DIS values, parameter derivatives and moving Wcut checks',flush=True)

if __name__=='__main__':main()
