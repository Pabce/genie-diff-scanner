#!/usr/bin/env python3
"""Gaussian rules against locked native bin measures, with checkpointed AD checks.

This reuses independent native histogram exports. It does not generate events
or promote an untested cross-section integral from moment agreement.
"""
import argparse, contextlib, fcntl, hashlib, json, threading, time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_histogram_quadrature as g, nuclear_general as n

ROOT=Path(__file__).resolve().parents[1]
SEED=ROOT/'audit/full-port-execution-2026-10-31/nuclear/qualification-v8'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)

@contextlib.contextmanager
def slot(label):
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print(label+': waiting or active; previous cases checkpointed',flush=True)
    worker=threading.Thread(target=pulse,daemon=True);worker.start();print(label,flush=True)
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);yield
    finally:stop.set();worker.join()
    time.sleep(.1)

def reference(record,case,*,condition=None,order=64):
    """Independent NumPy per-native-bin projection; clipping root by bisection."""
    mass=record['nucleon_mass'];kf=record['kf'];offset=case['removal']
    if case['mode']=='br' and case.get('useparam',False) and case['a']>=6:offset=record['binding_parameterized']
    momdep=case['mode']=='local' and case['momdep'];positive=case['positive']
    if condition is not None:momdep=positive=condition
    edges=np.linspace(0.,case['pmax'],len(record['probabilities'])+1);low=edges[:-1];high=edges[1:].copy();prob=np.array(record['probabilities'])
    def removal(p):return np.sqrt(mass*mass+kf*kf)+offset-np.sqrt(mass*mass+p*p) if momdep else np.zeros_like(p)+offset
    if positive and momdep and removal(case['pmax'])<0:
        a,b=0.,case['pmax']
        for _ in range(80):
            mid=(a+b)/2
            if removal(mid)>0:a=mid
            else:b=mid
        high=np.maximum(low,np.minimum(high,(a+b)/2))
        prob=prob*(high-low)/np.diff(edges)
    acceptance=float(np.sum(prob));prob=prob/acceptance
    x,w=np.polynomial.legendre.leggauss(order);p=low[:,None]+(high-low)[:,None]*(x+1)/2;weight=prob[:,None]*w/2
    er=removal(p)
    values=np.array([np.sum(weight*f) for f in (p,p*p,np.exp(-p),np.cos(3*p),er,p*p*er)])
    return low,high,prob,values,acceptance

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--max-cases',type=int);args=ap.parse_args();out=args.output.resolve()
    original=json.loads((SEED/'identity.json').read_text())
    for group in ('native_hashes','verified_runtime_images'):
        for path,digest in original[group].items():assert sha(path)==digest,path
    sources=['src/genie_diff_scanner/models/nuclear_histogram_quadrature.py','src/genie_diff_scanner/models/nuclear_general.py','src/genie_diff_scanner/models/nuclear_radial.py','scripts/validate_nuclear_histogram_quadrature.py','uv.lock']
    identity=dict(native_identity_sha256=sha(SEED/'identity.json'),native_commit=original['genie_commit'],sources={p:sha(ROOT/p) for p in sources},jax=jax.__version__,orders=[8,16,32],native_projection='Original native bin masses; independent NumPy 32/64 per-bin Gauss; positive-removal cap independently bisected',scope='Numerical Gaussian rule for exact native conditional histogram, not a nuclear cross-section average')
    if out.exists():
        if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Fresh output or exact identity resume required')
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    receipts=sorted(SEED.glob('*.receipt.json'));cases={};native_hashes={}
    for receipt in receipts:
        metadata=json.loads(receipt.read_text());path=receipt.with_name(receipt.name.replace('.receipt.json','.json'));assert sha(path)==metadata['sha256'];cases[path.stem]=(json.loads(path.read_text()),metadata['case']);native_hashes[str(path)]=sha(path);native_hashes[str(receipt)]=sha(receipt)
    save(out/'native-inputs.json',native_hashes)
    progress=json.loads((out/'progress.json').read_text()) if (out/'progress.json').exists() else []
    compiled={order:jax.jit(lambda lo,hi,p,order=order:g.uniform_bins(lo,hi,p,order=order)) for order in (8,16,32)}
    for index,(label,(record,case)) in enumerate(cases.items()):
        if args.max_cases is not None and index>=args.max_cases:break
        if index<len(progress):assert progress[index]['case']==label;continue
        with slot(f'Native histogram Gaussian rule {index+1}/{len(cases)} {label}'):
            low,high,prob,expected,acceptance=reference(record,case);ref32=reference(record,case,order=32)[3];results=[]
            for order in (8,16,32):
                rule=compiled[order](low,high,prob);assert bool(rule.valid);p=np.array(rule.nodes);weight=np.array(rule.weights);mass=record['nucleon_mass'];kf=record['kf'];offset=record['binding_parameterized'] if case['mode']=='br' and case.get('useparam',False) and case['a']>=6 else case['removal'];er=np.sqrt(mass*mass+kf*kf)+offset-np.sqrt(mass*mass+p*p) if case['mode']=='local' and case['momdep'] else p*0+offset
                actual=np.array([np.dot(weight,f) for f in (p,p*p,np.exp(-p),np.cos(3*p),er,p*p*er)])
                # Exact polynomial moment comparison uses stable per-bin
                # polynomial averages, avoiding subtraction of close powers.
                l,h=low/case['pmax'],high/case['pmax'];moment_errors=[]
                for power in range(2*order):
                    exact=np.sum(prob*sum(l**j*h**(power-j) for j in range(power+1))/(power+1));value=np.dot(weight,(p/case['pmax'])**power);moment_errors.append(abs(value-exact))
                if max(moment_errors)>2e-12:raise AssertionError((label,order,'polynomial moments',max(moment_errors)))
                results.append(dict(order=order,max_moment_abs_error=max(moment_errors),values=actual.tolist(),max_projection_abs_error=float(np.max(abs(actual-expected)))))
            refinement=float(np.max(abs(np.array(results[2]['values'])-results[1]['values'])));native_refinement=float(np.max(abs(expected-ref32)))
            if results[-1]['max_projection_abs_error']>2e-12 or refinement>2e-12 or native_refinement>2e-13:raise AssertionError((label,'projection/refinement',results,refinement,native_refinement))
            progress.append(dict(case=label,acceptance=acceptance,rules=results,max_16_to_32_refinement=refinement,native_32_to_64_refinement=native_refinement));save(out/'progress.json',progress)
    derivatives=[]
    for mode in ('local','br'):
        record,case=cases[mode+'-derivative-base'];spec=n.HistogramSpec.at(case['pmax']);mass=record['nucleon_mass'];kf=record['kf'];condition=mode=='local'
        names=['pmax','cutoff','src','removal'] if condition else ['pmax','cutoff','kf_override']
        vector=jnp.array([case['pmax'],case['cutoff'],case['src'],case['removal']]) if condition else jnp.array([case['pmax'],case['cutoff'],kf])
        n.derivative_domain(n.LocalParameters(*vector[:3]) if condition else n.BRParameters(*vector[:2]),kf,spec,['pmax','cutoff','src_fraction'] if condition else ['pmax','cutoff','kf'])
        def evaluate(v,order):
            hist=n.local_histogram(n.LocalParameters(*v[:3]),kf,spec) if condition else n.br_histogram(n.BRParameters(*v[:2]),v[2],spec)
            lo,hi,prob=hist.edges[:-1],hist.edges[1:],hist.masses
            if condition:lo,hi,prob,_=n.positive_removal_histogram(hist,kf,mass,v[3],momentum_dependent=True)
            rule=g.uniform_bins(lo,hi,prob,order=order);p=rule.nodes;er=n.local_removal_energy(p,kf,mass,v[3] if condition else case['removal'],momentum_dependent=condition)
            return jnp.array([jnp.dot(rule.weights,f) for f in (p,p*p,jnp.exp(-p),jnp.cos(3*p),er,p*p*er)])
        with slot('Gaussian rule live derivatives '+mode):
            fine=np.array(jax.jit(jax.jacfwd(lambda v:evaluate(v,32)))(vector));coarse=np.array(jax.jit(jax.jacfwd(lambda v:evaluate(v,16)))(vector));reverse=np.array(jax.jit(jax.jacrev(lambda v:evaluate(v,32)))(vector));refinement=float(np.max(abs(fine-coarse)));reverse_error=float(np.max(abs(fine-reverse)))
            if not np.all(np.isfinite(fine)) or not np.all(np.isfinite(coarse)) or not np.all(np.isfinite(reverse)) or refinement>2e-10 or reverse_error>2e-10:raise AssertionError((mode,'AD refinement',refinement,reverse_error))
            for column,name in enumerate(names):
                for step in (1e-6,3e-7):
                    pair=[]
                    for sign in (-1,1):
                        rr,cc=cases[f'{mode}-fd-{name}-{step}-{sign}'];pair.append(reference(rr,cc,condition=True if condition else None)[3])
                    fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fine[:,column]-fd)/(1+abs(fine[:,column]))))
                    if not np.isfinite(error) or error>3e-7:raise AssertionError((mode,name,step,error))
                    derivatives.append(dict(mode=mode,parameter=name,step=step,max_scaled_error=error,max_16_to_32_ad_refinement=refinement,max_forward_reverse_error=reverse_error));save(out/'derivatives.json',derivatives)
    for path,digest in identity['sources'].items():assert sha(ROOT/path)==digest
    save(out/'summary.json',dict(passed=True,complete_cases=len(progress)==len(cases),native_histograms=len(progress),native_fd_comparisons=len(derivatives),fresh_native_calls=0,max_moment_abs_error=max(r['max_moment_abs_error'] for p in progress for r in p['rules']),max_projection_abs_error=max(p['rules'][-1]['max_projection_abs_error'] for p in progress),max_16_to_32_refinement=max(p['max_16_to_32_refinement'] for p in progress),max_native_fd_scaled_error=max(d['max_scaled_error'] for d in derivatives),scope=identity['scope'],limitations=['General cross-section convergence must be checked separately','No nuclear radius or direction average','Histogram topology and endpoint-carrying pmax restrictions unchanged','Fixed-radius conditional law; radius movement needs moving-shell integration']))
    print('Gaussian histogram quadrature validation complete',flush=True)

if __name__=='__main__':main()
