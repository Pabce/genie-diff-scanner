#!/usr/bin/env python3
"""Retained-removal gradients: direct nuclear FD plus an explicit FF bridge.

Unlaunched until the hardened native observer and value pilot pass. All 42
integrated FF gradients are refined; four native representatives complement
the sealed stationary all-XML dependency. Each direct coordinate checkpoints
independently and yields the shared heavy lock.
"""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_qel_high_energy as h,nuclear_qel_local as l
from genie_diff_scanner.models import nuclear_general as n,nuclear_qel_com as q,free_weak as w
from validate_nuclear_histogram_quadrature import slot,save
from validate_nuclear_qel_high_energy import parse_native
ROOT=Path(__file__).resolve().parents[1];AUDIT=ROOT/'audit/full-port-execution-2026-10-31'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();out=args.output.resolve();pilot=args.pilot.resolve()
    assert read(pilot/'summary.json')['passed']
    point_bridge=pilot.parent/'point-bridge-v2/summary.json';assert read(point_bridge)['passed']
    composition=pilot.parent/'compositional-bridge-v1/result.json';assert read(composition)['passed']
    prior=read(pilot/'identity.json');assert all(sha(p)==v for p,v in prior['files'].items())
    build=read(ROOT/'out/reference/nuclear-qel-high-energy-build.json');binary=ROOT/'out/reference/nuclear_qel_high_energy'
    assert sha(binary)==build['binary_sha256']
    for path,digest in build['sources'].items():assert sha(ROOT/path)==digest
    meta,profile,_,_=parse_native(pilot/'case-1/p16-q128-phi32.jsonl')
    assert profile['probe']==14 and profile['energy']==12. and profile['resolved_removal_offset']==.0317
    parameters={key:float(value['value']) for group in ('elastic_registry','axial_registry','registry') for key,value in meta[group].items() if key in w.cc_parameter_keys()}
    keys=sorted(parameters);assert len(keys)==42
    ff0=jnp.array([parameters[k] for k in keys]);coords0=jnp.array([1.0005,.70037,.2,.0317,12.])
    names=['pmax','cutoff','src_fraction','removal','energy']
    representatives=['QEL-CC-XSecScale','BBA07-Gep-p2','QEL-Ma','AnomMagnMoment-P']
    assert all(k in keys for k in representatives)
    medium=l.Medium(profile['nucleus_mass'],profile['remnant_mass'],profile['isobar_mass'],meta['local_hbarc'],meta['pauli_hbarc'])
    spec=q.Spec(n.Target(12,6,True),14)
    rs=h.RemovalSpec(n.HistogramSpec.at(float(coords0[0])),momentum_dependent=True,force_positive=True)
    options={k:meta[k] for k in ('gf','pion_mass','q2_min')}
    files=dict(prior['files']);files.update(read(composition)['files'])
    files.update({str(p):sha(p) for p in (Path(__file__),point_bridge,composition,pilot/'summary.json',pilot/'identity.json',AUDIT/'nuclear-qel-stationary/seal.json',AUDIT/'nuclear-qel-stationary/qualification-v3/summary.json')})
    for path,digest in build['sources'].items():files[str(ROOT/path)]=digest
    runtime=read(AUDIT/'nuclear-qel-local/qualification-v1/identity.json')
    for group in ('native_sources','xml','pdg'):files.update(runtime[group])
    assert all(sha(p)==v for p,v in files.items())
    identity={'files':files,'parameters':parameters,'coordinates':dict(zip(names,map(float,coords0))),
      'pure_orders':[[16,64],[32,128]],'native_orders':[[16,64,16],[32,128,32]],
      'direct_coordinates':names+representatives,'nuclear_absolute_steps':[1e-6,3e-7],
      'energy_ff_relative_steps':[1e-4,3e-5],
      'gates':{'value_relative':3e-8,'gradient_scaled':5e-6,'gradient_refinement_scaled':2e-7},
      'scope':'C12 nu_mu E12 positive correlated non-MB LocalFGM retained-removal expectation; fixed histogram topology; no radial average or native branch-dispatch closure',
      'gradient_metric':'absolute derivative error times max(abs(coordinate),.1), divided by nominal native cross section',
      'ff_composition':'All 42 native stationary XML derivatives are sealed. Outer latent histogram nodes, weights, positive-removal cap and Er are independent of FF controls. Every integrated FF gradient is refined here; four representatives receive direct native integrated two-step FD. This does not certify arbitrary nuclear states.'}
    if out.exists():assert args.resume and read(out/'identity.json')==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)

    def native(label,coordinates,order,overrides=None):
        request=out/(label+'.txt');output=out/(label+'.jsonl');receipt_path=out/(label+'.receipt.json')
        pmax,cutoff,src,removal,energy=map(float,coordinates);po,qo,phio=order
        row=[14,12,6,energy,pmax,cutoff,src,removal,1,1,'UseNuclearModel',po,-1]
        content=' '.join(format(x,'.17g') if isinstance(x,float) else str(x) for x in row)+'\n'
        if request.exists():assert request.read_text()==content
        else:request.write_text(content)
        command=[str(binary),str(request),str(output),'1','1e-10',str(qo),str(phio)]
        command += [key+'='+format(value,'.17g') for key,value in (overrides or {}).items()]
        if receipt_path.exists():
            receipt=read(receipt_path);assert receipt['command']==command and receipt['request_sha256']==sha(request) and receipt['output_sha256']==sha(output)
            assert all(sha(p)==v for p,v in receipt['images'].items())
        else:
            assert not output.exists(),'Preserve unreceipted output'
            begin=time.monotonic()
            with (out/(label+'.log')).open('w') as log:
                code=subprocess.run(command,env=dict(os.environ,GENIE='/Users/pbarham/opt/genie-dev'),stdout=log,stderr=subprocess.STDOUT).returncode
            assert code==0,label
            mm,pp,parts,total=parse_native(output)
            save(receipt_path,{'command':command,'request_sha256':sha(request),'output_sha256':sha(output),'seconds':time.monotonic()-begin,'images':{p:sha(p) for p in mm['loaded_images'] if Path(p).is_file()}})
        mm,pp,parts,total=parse_native(output)
        actual={k:float(v['value']) for group in ('elastic_registry','axial_registry','registry') for k,v in mm[group].items() if k in parameters}
        assert actual=={**parameters,**(overrides or {})}
        assert pp['energy']==energy and pp['resolved_removal_offset']==removal
        registry=pp['nuclear_registry'];expected={'LFG-MomentumMax':pmax,'LFG-MomentumCutOff':cutoff,'SRC-Fraction':src,pp['selected_removal_key']:removal}
        assert all(float(registry[k]['value'])==v for k,v in expected.items())
        for key,flag in (('LFG-MomentumDependentErmv',True),('LFG-ForcePositiveErmv',True),('LFG-UseMBDistForNegativeErmv',False)):
            assert (str(registry[key]['value']).lower() in ('true','1'))==flag
        return total['value']

    baseline=[]
    for order in identity['native_orders']:
        with slot('Retained-removal native gradient baseline '+str(order)):
            assert all(sha(p)==v for p,v in files.items())
            baseline.append(native('nominal-p%d-q%d-phi%d'%tuple(order),coords0,order))
        time.sleep(2)
    scale=max(abs(baseline[-1]),1e-28)
    def evaluate(ff,coordinates,order):
        pmax,cutoff,src,removal,energy=coordinates
        return h.expectation(dict(zip(keys,ff)),n.LocalParameters(pmax,cutoff,src),h.RemovalParameters(removal),medium,spec,rs,energy,momentum_order=order[0],angular_order=order[1],**options).total
    pure=[]
    for order in identity['pure_orders']:
        path=out/('pure-p%d-q%d.json'%tuple(order))
        if path.exists():pure.append(read(path));continue
        with slot('Retained-removal all 42 FF and five nuclear/energy gradients '+str(order)):
            assert all(sha(p)==v for p,v in files.items())
            start=time.monotonic();value,gradient=jax.jit(jax.value_and_grad(lambda ff,coords:evaluate(ff,coords,order),argnums=(0,1)))(ff0,coords0)
            jax.block_until_ready((value,gradient))
            record={'orders':order,'value':float(value),'ff_gradient':np.asarray(gradient[0]).tolist(),'coordinate_gradient':np.asarray(gradient[1]).tolist(),'seconds':time.monotonic()-start}
            assert np.isfinite(record['value']) and np.isfinite(record['ff_gradient']).all() and np.isfinite(record['coordinate_gradient']).all()
            save(path,record);pure.append(record);print({k:v for k,v in record.items() if not k.endswith('gradient')},flush=True)
        time.sleep(2)
    ff_scale=np.maximum(np.abs(np.asarray(ff0)),.1);coord_scale=np.maximum(np.abs(np.asarray(coords0)),.1)
    refinement={'value_native':abs(pure[-1]['value']-baseline[-1])/scale,'native_value_refinement':abs(baseline[-1]-baseline[0])/scale,
      'pure_value_refinement':abs(pure[-1]['value']-pure[0]['value'])/scale,
      'ff_scaled':float(np.max(abs(np.subtract(pure[-1]['ff_gradient'],pure[0]['ff_gradient']))*ff_scale/scale)),
      'nuclear_scaled':float(np.max(abs(np.subtract(pure[-1]['coordinate_gradient'],pure[0]['coordinate_gradient']))*coord_scale/scale))}
    save(out/'refinement.json',refinement)
    assert refinement['value_native']<3e-8 and max(refinement['native_value_refinement'],refinement['pure_value_refinement'],refinement['ff_scaled'],refinement['nuclear_scaled'])<2e-7,refinement
    checks=[]
    for coordinate in identity['direct_coordinates']:
        check_path=out/(coordinate+'-check.json')
        if check_path.exists():
            record=read(check_path);assert all(sha(p)==v for p,v in record['files'].items());checks.append(record);continue
        nuclear=coordinate in names;index=names.index(coordinate) if nuclear else keys.index(coordinate)
        center=float(coords0[index] if nuclear else ff0[index]);coordinate_scale=max(abs(center),.1)
        steps=identity['nuclear_absolute_steps'] if nuclear and coordinate!='energy' else [f*coordinate_scale for f in identity['energy_ff_relative_steps']]
        rows=[];paths=[]
        with slot(f'Retained-removal native FD {len(checks)+1}/{len(identity["direct_coordinates"])} {coordinate}'):
            assert all(sha(p)==v for p,v in files.items())
            for step in steps:
                derivatives=[]
                for rule_index,order in enumerate(identity['native_orders']):
                    pair=[]
                    for sign in (-1,1):
                        coords=np.asarray(coords0).copy();overrides={}
                        if nuclear:coords[index]+=sign*step
                        else:overrides[coordinate]=center+sign*step
                        label=f'{coordinate}-h{step:.17g}-s{sign}-p{order[0]}-q{order[1]}-phi{order[2]}'
                        pair.append(native(label,coords,order,overrides));paths += [out/(label+ext) for ext in ('.txt','.jsonl','.receipt.json')]
                    derivatives.append((pair[1]-pair[0])/(2*step))
                analytic=pure[-1]['coordinate_gradient' if nuclear else 'ff_gradient'][index]
                record={'step':step,'native_derivatives':derivatives,'analytic':analytic,
                    'scaled_native_error':abs(analytic-derivatives[-1])*coordinate_scale/scale,
                    'scaled_native_refinement':abs(derivatives[-1]-derivatives[0])*coordinate_scale/scale}
                rows.append(record);save(out/(coordinate+'-partial.json'),rows);print(coordinate,record,flush=True)
                assert record['scaled_native_error']<5e-6 and record['scaled_native_refinement']<2e-7,record
            record={'coordinate':coordinate,'rows':rows,'files':{str(p):sha(p) for p in paths}}
            save(check_path,record);checks.append(record);save(out/'progress.json',{'completed_coordinates':len(checks),'required_coordinates':len(identity['direct_coordinates'])})
        time.sleep(2)
    assert all(row['scaled_native_error']<5e-6 and row['scaled_native_refinement']<2e-7 for check in checks for row in check['rows'])
    save(out/'summary.json',{'passed':True,'scope':identity['scope'],'ff_composition':identity['ff_composition'],'all_integrated_ff_gradients':42,'direct_native_coordinates':len(checks),'steps_per_coordinate':2,'refinement':refinement,
      'maximum_scaled_native_error':max(row['scaled_native_error'] for check in checks for row in check['rows']),
      'maximum_scaled_native_refinement':max(row['scaled_native_refinement'] for check in checks for row in check['rows']),
      'native_dispatch_acceptance':False,'full_nuclear_QE_acceptance':False})
    print('Retained-removal native gradient qualification complete',flush=True)

if __name__=='__main__':main()
