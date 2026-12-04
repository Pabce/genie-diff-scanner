#!/usr/bin/env python3
"""Independent scanner checks of nuclear Wcut surface and cached bulk terms."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.observables import inelastic_c12 as f
from genie_diff_scanner.models import inelastic_bound as b,res_em,dis_join
from genie_diff_scanner.assets.grv98 import load
from validate_nuclear_inelastic import write,sha,ROOT


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--base-audit',type=Path,required=True)
    args=ap.parse_args();out=args.output;binary=ROOT/'out/reference/nuclear_inelastic';base=json.loads((args.base_audit/'identity.json').read_text())
    identity={'script':sha(__file__),'base_identity':sha(args.base_audit/'identity.json'),'sources':{str(x.relative_to(ROOT)):sha(x) for x in (ROOT/'src').rglob('*.py')},'binary':sha(binary)}
    for path,value in base['native'].items():
        if sha(path)!=value:raise RuntimeError('Native environment changed')
    if out.exists():
        if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Use fresh output or exact resume')
    else:out.mkdir(parents=True);write(out/'identity.json',identity)
    def native(label,rows,cut,mode):
        dest=out/(label+'.jsonl');rec=out/(label+'.receipt.json');inp=out/(label+'.txt')
        data=''.join(' '.join(format(float(v),'.17g') for v in r)+'\n' for r in rows);request={'cut':cut,'mode':mode,'input_sha256':hashlib.sha256(data.encode()).hexdigest()}
        if rec.exists():
            saved=json.loads(rec.read_text());assert saved['request']==request and saved['output_sha256']==sha(dest)
        else:
            if dest.exists():raise RuntimeError('Unreceipted partial output')
            inp.write_text(data);cmd=[str(binary),mode,str(inp),str(dest),f'Wcut={cut:.17g}'];print(label,len(rows),'native states',flush=True)
            with (out/(label+'.log')).open('w') as log:subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
            write(rec,{'request':request,'output_sha256':sha(dest),'command':cmd})
        return np.array([[x['res'],x['dis']] for x in map(json.loads,dest.read_text().splitlines()[1:])])
    grid=load(Path(os.environ['GENIE'])/'data/evgen/pdfs/GRV98lo_patched.LHgrid');p=f.Parameters();c=p.common
    e,ep,co=2.222,1.1,.9;me=c.electron_mass;ki=np.sqrt(e*e-me*me);kf=np.sqrt(ep*ep-me*me)
    q=np.array([-kf*np.sqrt(1-co*co),0.,ki-kf*co]);q3=np.linalg.norm(q);q0=e-ep;q2=q3*q3-q0*q0
    qhat=q/q3;z=np.array([0.,0.,1.]);v1=z-qhat*qhat[2];v1/=np.linalg.norm(v1);v2=np.cross(qhat,v1)
    nodes,weights=np.polynomial.legendre.leggauss(24);phi=(nodes+1)*np.pi/2;weights=weights/2
    rows=[];ww=[];groups=[]
    for n in [False,True]:
        pdg=c.neutron_mass if n else c.proton_mass
        for pn in [.18,.25]:
            en=p.nuclear.target_mass-np.sqrt(p.nuclear.remnant_masses[int(n)]**2+pn*pn);m=np.sqrt(en*en-pn*pn)
            start=len(rows)
            for which in ['res','dis']:
                w=c.wcut if which=='res' else np.sqrt(m*m+(c.wcut*c.wcut-pdg*pdg)*m/pdg)
                dw=1. if which=='res' else c.wcut*m/(pdg*w)
                t=(m*m+2*en*q0-q2-w*w)/(2*pn*q3)
                if abs(t)>=1:continue
                for angle,weight in zip(phi,weights):
                    vec=pn*(t*qhat+np.sqrt(1-t*t)*(np.cos(angle)*v1+np.sin(angle)*v2))
                    rows.append([e,ep,co,*vec,int(n)]);ww.append(weight*w/(2*pn*q3)*dw)
            groups.append((n,pn,start,len(rows)))
    eps=1e-8;plus=native('surface-plus',rows,c.wcut+eps,'states');minus=native('surface-minus',rows,c.wcut-eps,'states')
    norm=res_em.normalizations(p.res,c,f.rules().normalization);reports=[]
    fn=jax.jit(jax.jacfwd(lambda cut,pn,n:f.angular_integral(grid,p._replace(common=c._replace(wcut=cut)),e,ep,co,pn,n,f.rules(2,12,24),norm)))
    for n,pn,lo,hi in groups:
        reference=np.sum((plus[lo:hi]-minus[lo:hi])*np.array(ww[lo:hi])[:,None],axis=0)
        ad=np.asarray(fn(c.wcut,pn,n));np.testing.assert_allclose(ad,reference,rtol=3e-6,atol=1e-3)
        reports.append({'neutron':n,'momentum':pn,'ad':ad.tolist(),'scanner_surface':reference.tolist()})
    write(out/'direct-surface-checks.json',reports);print('Direct Wcut surfaces passed',flush=True)
    # Interior spline motion: fixed scanner states, away from both sharp joins.
    rows=np.array([[e,ep,co,.1,.04,z,n] for z in [-.17,-.04,.08,.2] for n in [0,1]])
    def states(cut):
        pp=p._replace(common=c._replace(wcut=cut))
        def one(row):
            n=row[-1]==1;join=dis_join.build(pp.dis,pp.common,n)
            return b.state(grid,pp,pp.nuclear,pp.nuclear_dis,*row[:3],row[3:6],n,norm,join)
        return jax.vmap(one)(jnp.asarray(rows))
    ad=np.asarray(jax.jit(jax.jacfwd(states))(c.wcut));reports=[]
    for h in [1e-6,3e-7]:
        plus=native(f'bulk-{h}-plus',rows,c.wcut+h,'states-cached');minus=native(f'bulk-{h}-minus',rows,c.wcut-h,'states-cached');fd=(plus-minus)/(2*h)
        np.testing.assert_allclose(ad,fd,rtol=3e-5,atol=2e-4)
        reports.append({'step':h,'ad':ad.tolist(),'native_fd':fd.tolist()})
    write(out/'cached-bulk-checks.json',reports);write(out/'complete.json',{'surface_states':len(ww),'bulk_states':len(rows),'status':'passed'})


if __name__=='__main__':main()
