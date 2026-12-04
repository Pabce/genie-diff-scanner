#!/usr/bin/env python3
"""Checkpointed native-GENIE/JAX C12 MEC validation; no event generation."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import time
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models.mec_c12 import load_c12, Parameters, density
from genie_diff_scanner.observables.mec_bins import Bin, bin_value_and_jacobian
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def reference_nodes(model,e,b,cut,order,eb=.02):
    """Independent NumPy construction of reference quadrature; no JAX values."""
    m=Parameters().electron_mass;ki=np.sqrt(e*e-m*m)
    q0=np.asarray(model.inclusive.q0);q3=np.asarray(model.inclusive.q3)
    shift=-2*eb
    lo=max(b.eprime_min,e-shift-q0[-1]);hi=min(b.eprime_max,e-shift-q0[0])
    if hi<=lo:return
    # Independent scalar polynomial-root partitioning for the native oracle.
    crossings=[]
    def real_roots(coeff):
        return [float(z.real) for z in np.roots(coeff) if abs(z.imag)<1e-12]
    for momentum,radii in ((ki,q3),(e,(q3[0],q3[-1]))):
        for radius in radii:
            for cosine in (b.cosine_min,b.cosine_max):
                for kfinal in real_roots([1,-2*momentum*cosine,momentum**2-radius**2]):
                    if kfinal>0:crossings.append(np.sqrt(kfinal*kfinal+m*m))
    for radius in q3:
        crossings.extend(real_roots([1,-2*ki,ki*ki-radius*radius-(1-ki/e)*m*m+cut*ki/e]))
    for radius in (q3[0],q3[-1]):crossings.extend(real_roots([1,-2*e,e*e-radius*radius+cut]))
    k=(cut+m*m)/(2*e)
    for cosine in (b.cosine_min,b.cosine_max):
        crossings.extend(real_roots([1-cosine*cosine,-2*k,k*k+cosine*cosine*m*m]))
    edges=np.unique(np.clip(np.r_[lo,hi,e-shift-q0,crossings],lo,hi))
    x,w=np.polynomial.legendre.leggauss(order);x=(x+1)/2;w=w/2
    for a,z in zip(edges[:-1],edges[1:]):
        for ep,we in zip(a+(z-a)*x,(z-a)*w):
            kf=np.sqrt(ep*ep-m*m);omega=e-ep
            cguard=lambda qsq:(e*e+kf*kf-qsq)/(2*e*kf)
            cl=max(b.cosine_min,cguard(q3[-1]**2));ch=min(b.cosine_max,cguard(q3[0]**2),cguard(omega*omega+cut))
            if ch<=cl:continue
            ce=np.unique(np.clip(np.r_[cl,ch,(ki*ki+kf*kf-q3*q3)/(2*ki*kf)],cl,ch))
            for ca,cz in zip(ce[:-1],ce[1:]):
                for c,wc in zip(ca+(cz-ca)*x,(cz-ca)*w):yield [e,ep,c,1.,eb,we*wc]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--reuse-native-from',type=Path)
    args=parser.parse_args()
    if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):parser.error('Unset ambient XML/PDG overrides')
    g=Path(os.environ['GENIE']);d=g/'data/evgen/hadron_tensors/crpa_susav2'
    model,assets=load_c12(d/'SuSAv2_1000060120_MEC_EM.dat')
    binary=ROOT/'out/reference/mec_c12'
    source_files=list((ROOT/'src').rglob('*.py'))+[Path(__file__),ROOT/'reference/mec_c12.cxx',ROOT/'reference/export_genie_runtime.cxx',ROOT/'uv.lock']
    native_files=list((g/'config').rglob('*.xml'))+list((g/'lib').glob('*.dylib'))
    for rel in ('src/Physics/Multinucleon/XSection/SuSAv2MECPXSec.cxx','src/Physics/HadronTensors/TabulatedLabFrameHadronTensor.cxx','src/Framework/Numerical/BLI2DNonUnifObjectGrid.h','src/Physics/Multinucleon/XSection/MECUtils.cxx','src/Framework/Conventions/Constants.h','src/Framework/Conventions/Units.h','data/evgen/catalogues/pdg/genie_pdg_table.txt'):native_files.append(g/rel)
    identity={'binary':sha(binary),'sources':{str(p.relative_to(ROOT)):sha(p) for p in source_files},
              'native':{str(p):sha(p) for p in native_files},'assets':[{'path':a.path,'sha256':a.sha256,'compatibility_zero_rows':a.compatibility_zero_rows} for a in assets],
              'build_command':json.loads((ROOT/'out/reference/mec-build-command.json').read_text()),
              'tune':'G21_11a_00_000','cut':.02,'jax':jax.__version__,'x64':jax.config.x64_enabled,'devices':[str(x) for x in jax.devices()]}
    out=args.output.resolve()
    if out.exists():
        if not args.resume or json.loads((out/'identity.json').read_text())!=identity:parser.error('Existing/mismatched snapshot; use fresh output or matching --resume')
    else:out.mkdir(parents=True);write(out/'identity.json',identity)
    seed=args.reuse_native_from
    if seed:
        old=json.loads((seed/'identity.json').read_text())
        for key in ('binary','native','assets','tune','cut'):
            if old[key]!=identity[key]:raise RuntimeError('Native reuse identity mismatch: '+key)
    def native(label,rows,summed=False):
        dest=out/(label+'.jsonl');rec=out/(label+'.receipt.json');inp=out/(label+'.txt')
        array=np.asarray(list(rows),dtype=float)
        data=''.join(' '.join(format(v,'.17g') for v in r)+'\n' for r in array)
        input_hash=hashlib.sha256(data.encode()).hexdigest()
        if seed and not rec.exists() and (seed/(label+'.receipt.json')).exists():
            saved=json.loads((seed/(label+'.receipt.json')).read_text())
            source=seed/dest.name
            if saved['input_sha256']!=input_hash or saved['output_sha256']!=sha(source):
                raise RuntimeError('Native seed case mismatch: '+label)
            shutil.copyfile(source,dest)
            saved['reused_from']=str(source.resolve());write(rec,saved)
        if rec.exists():
            saved=json.loads(rec.read_text())
            assert saved['input_sha256']==input_hash and saved['output_sha256']==sha(dest)
            print('Reusing '+label,flush=True)
        else:
            if dest.exists():raise RuntimeError('Unreceipted partial output: '+str(dest))
            inp.write_text(data);print(f'GENIE {label}: {len(array)} points',flush=True);start=time.monotonic()
            command=[str(binary),str(inp),str(dest)]+(['--sum'] if summed else [])
            with (out/(label+'.log')).open('w') as log:
                proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                while True:
                    try:code=proc.wait(timeout=15);break
                    except subprocess.TimeoutExpired:print(f'{label}: {time.monotonic()-start:.0f}s; partial output/log preserved',flush=True)
            if code:raise RuntimeError(label+' failed; inspect log')
            write(rec,{'command':command,'input_sha256':input_hash,'output_sha256':sha(dest),'seconds':time.monotonic()-start})
        return [json.loads(s) for s in dest.read_text().splitlines()]
    rows=[]
    for e in (.3,.56,1.161,2.222,3.0):
        for omega in (.015,.075,.12,.35,.7,1.995,2.01):
            if e-omega<=.001:continue
            for c in (-.2,.5,.8,.96,.9999):
                for scale,eb in ((1.,.02),(1.13,.031)):rows.append([e,e-omega,c,scale,eb,1.])
    # Independent native finite differences of beam, outgoing energy and angle.
    center=[.56313,.32137,.8037,1.,.02,1.];derivative_cases=[]
    for coordinate in range(5):
        for h in (1e-5,3e-6):
            a=center.copy();b=center.copy();a[coordinate]+=h;b[coordinate]-=h
            derivative_cases.append((coordinate,h,len(rows)));rows.extend([a,b])
    result=native('points',rows);ref=np.array([r['species'] for r in result[1:]])
    points=np.asarray(rows)
    vector=jax.jit(jax.vmap(lambda r:density(model,Parameters(scale=r[3],carbon_removal_energy=r[4]),r[0],r[1],r[2]).species))
    val=np.asarray(vector(points));np.testing.assert_allclose(val,ref,rtol=2e-10,atol=2e-7)
    grad=np.asarray(jax.jacfwd(lambda r:density(model,Parameters(scale=r[3],carbon_removal_energy=r[4]),r[0],r[1],r[2]).species)(np.array(center[:5])))
    fd_checks=[]
    for i,h,start in derivative_cases:
        fd=(ref[start]-ref[start+1])/(2*h)
        np.testing.assert_allclose(grad[:,i],fd,rtol=2e-6,atol=2e-5)
        fd_checks.append({'coordinate':['E','Ep','cosine','scale','carbon_removal_energy'][i],'step':h,'native_fd':fd.tolist(),'jax':grad[:,i].tolist()})
    point_report={'count':len(rows),'max_absolute_error':float(np.max(np.abs(val-ref))),
                  'max_relative_error_nonzero':float(np.max(np.abs((val-ref)[ref!=0]/ref[ref!=0]))),
                  'physical_zero_species':int(np.sum(ref==0)),'gradient_checks':fd_checks}
    write(out/'point-checks.json',point_report)
    cases=[('cut',.56,Bin(.29,.39,.85,.99),.03),('peak',2.222,Bin(1.60,1.94,.94,.98),.02),('shifted-support',2.222,Bin(.25,.35,.8,.9),.02)]
    f=jax.jit(bin_value_and_jacobian);bin_reports=[]
    for label,e,b,cut in cases:
        receipt=out/(label+'-comparison.json')
        if receipt.exists():bin_reports.append(json.loads(receipt.read_text()));print('Reusing JAX '+label,flush=True);continue
        p=Parameters(q2_min=cut);refbin=np.array(native(label+'-partitioned-bin',reference_nodes(model,e,b,cut,12),True)[1]['integral_nb'])
        levels=[]
        for n in (4,8,16):
            print(f'JAX {label}: order {n} values and derivatives',flush=True)
            v,j=f(model,p,e,b,gauss_legendre(n));v.species.block_until_ready()
            levels.append({'order':n,'value':np.asarray(v.species).tolist(),'jacobian':{k:np.asarray(x).tolist() for k,x in zip(p._fields,j)}})
        a,z=levels[-2:];atol=max(1e-13,1e-10*max(abs(refbin)))
        np.testing.assert_allclose(z['value'],refbin,rtol=2e-5,atol=atol)
        np.testing.assert_allclose(z['value'],a['value'],rtol=2e-5,atol=atol)
        for k in p._fields:np.testing.assert_allclose(z['jacobian'][k],a['jacobian'][k],rtol=2e-4,atol=1e-4)
        check={'name':label,'energy':e,'bin':b._asdict(),'cut':cut,'native_order12':refbin.tolist(),'refinement':levels}
        if label=='cut':
            checks=[]
            for h in (1e-5,3e-6):
                estimates=[]
                for sign in (-1,1):estimates.append(np.array(native(f'cut-partitioned-{h}-{sign}',reference_nodes(model,e,b,cut+sign*h,16),True)[1]['integral_nb']))
                fd=(estimates[1]-estimates[0])/(2*h)
                np.testing.assert_allclose(z['jacobian']['q2_min'],fd,rtol=3e-4,atol=1e-3)
                checks.append({'step':h,'native_boundary_fd':fd.tolist()})
            check['cut_derivative_checks']=checks
        # External removal energy changes tensor coordinates AND domain endpoints.
        eb_checks=[]
        fd_order=12
        for h in (1e-5,3e-6):
            estimates=[]
            for sign in (-1,1):
                estimates.append(np.array(native(f'{label}-partitioned-eb-order{fd_order}-{h}-{sign}',reference_nodes(model,e,b,cut,fd_order,eb=.02+sign*h),True)[1]['integral_nb']))
            fd=(estimates[1]-estimates[0])/(2*h)
            np.testing.assert_allclose(z['jacobian']['carbon_removal_energy'],fd,rtol=5e-4,atol=max(1e-8,1e-9*max(abs(fd))))
            eb_checks.append({'step':h,'native_removal_energy_fd':fd.tolist()})
        check['removal_energy_derivative_checks']=eb_checks
        check['removal_energy_reference_order']=fd_order
        write(receipt,check);bin_reports.append(check)
    write(out/'summary.json',{'point_checks':point_report,'bins':bin_reports,'status':'passed','scope':'C12 electron QE only; strict complete inclusive MEC tensor, active external removal-energy shift; no total G21 fit'})
    print('MEC values, native finite differences, bin values and boundary derivatives passed',flush=True)

if __name__=='__main__':main()
