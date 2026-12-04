#!/usr/bin/env python3
"""Bounded checkpointed ordinary PhotonCOH physical-chart projection campaign."""
import argparse,contextlib,fcntl,json,os,sys,threading,time,traceback,shutil
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core import Target
from genie_diff_scanner.models import photon_coherent as density,photon_coherent_integrals as model
from genie_diff_scanner.models.high_energy_born import Constants as BornConstants
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from check_photon_coherent_measure import check as check_measure
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/photon-coherent'

@contextlib.contextmanager
def slot(label):
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('PhotonCOH integral '+label+'; waiting/active; each unit checkpointed',flush=True)
    thread=threading.Thread(target=pulse,daemon=True);thread.start();print(label,flush=True)
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);yield
    finally:stop.set();thread.join();time.sleep(2)


def independent_rule(bounds,orders,*,energy=None,target=None,constants=None,rule='gauss',panels=((0.,1.),(0.,1.)),threshold_map=False):
    # Independent native observer projection: does not call production nodes.
    xyz=[];ww=[]
    for i,((lo,hi),n) in enumerate(zip(bounds,orders)):
        z,w=np.polynomial.legendre.leggauss(n);edges=np.asarray((0.,1.) if i==0 else panels[i-1]);span=np.diff(edges)
        u=(z+1)/2;fractions=edges[:-1,None]+span[:,None]*u;weights=span[:,None]*w/2
        if threshold_map and i==1:fractions[0]=edges[0]+span[0]*u*u;weights[0]=span[0]*w*u
        fractions=fractions.ravel();weights=weights.ravel()
        xyz.append(lo+(hi-lo)*fractions);ww.append((hi-lo)*weights)
    points=np.array([[x,y,z] for x in xyz[0] for y in xyz[1] for z in xyz[2]])
    weights=np.array([a*b*c for a in ww[0] for b in ww[1] for c in ww[2]])
    if rule=='log-propagator':
        c=constants;e=float(energy);mass=target.Z*c.proton_mass+(target.A-target.Z)*c.neutron_mass
        ml=c.muon_mass;mw=c.born.mass_w;threshold=ml+mw
        delta=(2*e*mass-threshold**2)**2-4*(mass*threshold)**2
        root=np.sqrt(delta);lo=e/(2*e+mass)*(threshold**2+2*e*mass-root);hi=e/(2*e+mass)*(threshold**2+2*e*mass+root)
        s12=np.exp(np.log(lo)+(np.log(hi)-np.log(lo))*points[:,1])
        qlo=s12**2*mass/2/e/(2*e*mass-s12);qhi=s12-threshold**2
        q2=np.exp(np.log(qlo)+(np.log(qhi)-np.log(qlo))*points[:,2]);s=s12-q2
        # Independent native Lambda operation tree, not production chart calls.
        y=mw*mw/s;z=ml*ml/s;lam=1+y*y+z*z-2*y-2*z-2*y*z
        slope=s12/2*np.sqrt(lam);offset=ml*ml-mw*mw+s12/2*(1+y-z)
        aa=mw*mw;bb=ml*ml
        positive=bb*s+q2/s*((aa+bb)*(s-aa-bb)+4*aa*bb+aa*q2)
        physical=positive/(offset+slope)
        dlo=physical+slope*(1-bounds[0,1]);dhi=physical+slope*(1-bounds[0,0])
        assert np.all(np.isfinite(dlo)) and np.all(dlo>0) and np.all(dhi>dlo) and np.all(slope>0)
        span=np.log(dhi)-np.log(dlo);u=(points[:,0]-bounds[0,0])/(bounds[0,1]-bounds[0,0])
        points[:,0]=bounds[0,1]-dlo*np.expm1(span*u)/slope
        weights=weights/(bounds[0,1]-bounds[0,0])*np.exp(np.log(dlo)+span*u)*span/slope
    return points,weights


def bridge_native(native,old_campaign,new_config,out):
    """Reuse intact native vectors after a validator-only comparison repair."""
    old_campaign=Path(old_campaign).resolve();old=json.loads((old_campaign/'native/identity.json').read_text())
    for key in ('genie','genie_commit','environment','tune','configuration_namespace','native_profile'):
        assert old[key]==native.identity[key],('Native runtime drift',key)
    validator=str(Path(__file__).resolve());old_files=old['files'];new_files=native.identity['files']
    common=set(old_files)&set(new_files)
    changed={p for p in common if old_files[p]!=new_files[p]}
    assert changed=={validator},('Only the explicit validator repair may change',changed)
    assert all(sha(p)==h for p,h in old_files.items() if p!=validator),'Frozen physics/runtime drift'
    old_config=json.loads((old_campaign/'config.json').read_text());new_config=dict(new_config);new_config.pop('measure_check')
    assert old_config==new_config,'A validator bridge cannot change the physical/numerical profile'
    old_only=set(old_files)-set(new_files);new_only=set(new_files)-set(old_files)
    assert old_only=={str(old_campaign/'config.json')}
    assert new_only=={str(out/'config.json'),str(ROOT/'scripts/check_photon_coherent_measure.py')}
    items=[]
    for old_receipt in (old_campaign/'native/cache').glob('*.json'):
        r=json.loads(old_receipt.read_text());old_archive=old_receipt.with_suffix('.json.gz')
        assert digest(r['request'])==old_receipt.stem and sha(old_archive)==r['output_sha256']
        assert all(sha(p)==h for p,h in r['loaded_image_hashes'].items())
        request=dict(r['request']);request['identity']=native.identity_hash;key=digest(request)
        receipt=native.cache/(key+'.json');archive=native.cache/(key+'.json.gz')
        item=dict(source_receipt=str(old_receipt),source_receipt_sha256=sha(old_receipt),source_output_sha256=sha(old_archive),destination_receipt=str(receipt),same_rows_and_overrides=True,physics_source_unchanged=True)
        if receipt.exists():assert json.loads(receipt.read_text())['request']==request and sha(archive)==r['output_sha256']
        else:
            shutil.copyfile(old_archive,archive);saved=dict(r);saved['request']=request;saved['validator_only_reuse_bridge']=item;atomic_json(receipt,saved)
        items.append(item)
    atomic_json(out/'validator-only-source-receipt-bridge.json',dict(passed=True,old_identity_sha256=sha(old_campaign/'native/identity.json'),new_identity_sha256=sha(out/'native/identity.json'),changed_source={validator:dict(old=old_files[validator],new=new_files[validator])},changed_comparison='provisional point-grid epsilon threshold replaced by analytic map-conditioning bound and independent moment checks',science_gates_unchanged=True,reused=items))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--profile',choices=('full','bin'),default='full');ap.add_argument('--orders',nargs='+',default=['4,4,4','8,8,8']);ap.add_argument('--rule',choices=('gauss','log-propagator'),default='gauss');ap.add_argument('--n2-edges',nargs='+',type=float,default=[0.,1.]);ap.add_argument('--n3-edges',nargs='+',type=float,default=[0.,1.]);ap.add_argument('--threshold-map',action='store_true');ap.add_argument('--bridge-native-from',type=Path);ap.add_argument('--native-fd',action='store_true');a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    orders=[tuple(map(int,s.split(','))) for s in a.orders];assert all(len(s)==3 and min(s)>=2 for s in orders)
    bounds=np.array([[-1.,1.],[0.,1.],[0.,1.]]) if a.profile=='full' else np.array([[-.5,.4],[.1,.2],[.05,.15]])
    panels=(tuple(a.n2_edges),tuple(a.n3_edges))
    config=dict(measure_check='analytic-conditioning-envelope-v1',map_version=model.MAP_VERSION,threshold_map=a.threshold_map,panels=panels,rule=a.rule,profile=a.profile,orders=orders,bounds=bounds.tolist(),target=1000060120,probe_pdg=14,energy=1e5,native_fd=a.native_fd,owning_xml=[])
    config=json.loads(json.dumps(config));cp=out/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==config
    else:atomic_json(cp,config)
    seal=json.loads((BASE/'density-seal-v1/seal.json').read_text());assert seal['passed'];assert all(sha(p)==h for p,h in seal['hashes'].items()),'Accepted density seal drift'
    paths=[Path(p) for p in seal['hashes']]+[Path(__file__),ROOT/'src/genie_diff_scanner/models/photon_coherent_integrals.py',ROOT/'src/genie_diff_scanner/models/photon_coherent_stable.py',ROOT/'tests/test_photon_coherent_integrals.py',ROOT/'tests/test_photon_coherent_stable.py',ROOT/'scripts/check_photon_coherent_integrals_isolated.py',ROOT/'scripts/check_photon_coherent_measure.py',cp,Path('/Users/pbarham/opt/genie-dev/src/Physics/HELepton/XSection/HELeptonXSec.cxx'),Path('/Users/pbarham/opt/genie-dev/src/Physics/XSectionIntegration/GSLXSecFunc.cxx')]
    identity={str(p):sha(p) for p in paths};ip=out/'identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity
    else:atomic_json(ip,identity)
    native=DirectCampaign(out/'native',ROOT/'out/reference/photon_coherent_checked',paths,genie=Path(os.environ['GENIE']),tune='GHE19_00b_00_000',native_profile='C12 +14 E1e5 actual PhotonCOHPXSec chart density projection; exact dn1dn2dn3; no owning Integral',timeout=180)
    if a.bridge_native_from:bridge_native(native,a.bridge_native_from,config,out)
    meta=json.loads((BASE/'pilot-v1/inputs.json').read_text());c=density.Constants(BornConstants(*meta['born_constants']),*meta['other_constants']);target=Target(1000060120,12,6)
    vector=np.array([0.]) if a.profile=='full' else np.r_[0.,bounds.ravel()]
    scales=np.array([1.]) if a.profile=='full' else np.array([1.,1.,1.,.1,.1,.1,.1])
    def unpack(v):return 1e5*jnp.exp(v[0]),jnp.asarray(bounds) if a.profile=='full' else v[1:].reshape(3,2)
    def fn(v,order):
        e,b=unpack(v);return model.prediction({},e,target=target,probe_pdg=14,constants=c,bounds=b,orders=order,rule=a.rule,panels=panels,threshold_map=a.threshold_map).values
    def native_value(v,order):
        e=1e5*np.exp(v[0]);b=bounds if a.profile=='full' else v[1:].reshape(3,2);points,weights=independent_rule(b,order,energy=e,target=target,constants=c,rule=a.rule,panels=panels,threshold_map=a.threshold_map)
        raw=native('Default',[[target.pdg,14,float(e),*map(float,p),0] for p in points],{})
        assert raw[0]['born_constants']==meta['born_constants'] and raw[0]['other_constants']==meta['other_constants']
        values=np.array([r['value'] for r in raw[1:]]);assert all(r['valid_process'] for r in raw[1:])
        return float(values@weights),values,points,weights
    summaries=[]
    for order in orders:
        label='-'.join(map(str,order));arr=out/f'order-{label}.npz';report=arr.with_suffix('.json')
        if report.exists():
            saved=json.loads(report.read_text());assert sha(arr)==saved['sha256'];assert sha(out/f'native-{label}.npz')==saved['native_nodes_sha256'];summaries.append(saved);continue
        with slot(f'{a.profile} order {order} actual native projection'):
            nv,nvalues,points,weights=native_value(vector,order)
            if a.rule=='gauss':xyz,w,valid=model.nodes(bounds,orders=order,panels=panels,threshold_map=a.threshold_map)
            else:
                xyz,w,valid,supported=model.propagator_nodes(1e5,target=target,probe_pdg=14,constants=c,bounds=bounds,orders=order,panels=panels,threshold_map=a.threshold_map);assert supported
            if a.rule=='gauss':
                np.testing.assert_allclose(xyz,points,rtol=0,atol=2e-16);np.testing.assert_allclose(w,weights,rtol=3e-15,atol=0)
            else:
                measure=check_measure(1e5,bounds,order,panels,a.threshold_map,target,c,independent_rule)
                atomic_json(out/f'measure-{label}.json',measure)
            assert valid
            geometry=np.asarray(jax.jit(jax.vmap(lambda x:density.chart(1e5,*x,target_mass=target.Z*c.proton_mass+(target.A-target.Z)*c.neutron_mass,lepton_mass=c.muon_mass,mass_w=c.born.mass_w)))(jnp.asarray(points)))
            diagnostics=dict(native_negative=int(np.sum(nvalues<0)),native_zero=int(np.sum(nvalues==0)),nonfinite_geometry=int(np.sum(~np.isfinite(geometry))),negative_lambda=int(np.sum(geometry[:,4]<0)),reversed_q=int(np.sum(geometry[:,10]<=geometry[:,9])),minimum_native=float(nvalues.min()),maximum_native=float(nvalues.max()))
            atomic_json(out/f'domain-{label}.json',diagnostics)
            np.savez_compressed(out/f'native-{label}.npz',values=nvalues,points=points,weights=weights,geometry=geometry)
        with slot(f'{a.profile} order {order} value/full kinematic Jacobian'):
            started=time.monotonic();value=np.asarray(jax.jit(lambda v:fn(v,order))(jnp.asarray(vector)));jac=np.asarray(jax.jit(jax.jacfwd(lambda v:fn(v,order)))(jnp.asarray(vector)))
            denom=max(abs(nv),1e-300);error=float(abs(value[0]-nv)/denom)
            np.savez_compressed(arr,value=value,jacobian=jac,vector=vector,scales=scales,native=nv)
            r=dict(order=order,value=value.tolist(),native=nv,native_error=error,finite=bool(np.isfinite(value).all() and np.isfinite(jac).all()),seconds=time.monotonic()-started,sha256=sha(arr),diagnostics=diagnostics,native_nodes_sha256=sha(out/f'native-{label}.npz'))
            atomic_json(report,r);summaries.append(r);atomic_json(out/'progress.json',summaries);jax.clear_caches()
        if not r['finite'] or diagnostics['native_negative']:break
    checks=[]
    if a.native_fd and summaries[-1]['finite']:
        order=orders[-1];saved=np.load(out/f'order-{"-".join(map(str,order))}.npz');jac=saved['jacobian'][0];den=max(abs(float(saved['value'][0])),1e-300)
        for col in range(len(vector)):
            for fraction in (.001,.00025):
                dest=out/f'fd-{col}-{fraction}.json'
                # Resume replays every exact node/weight rule through the validated native
                # request/output cache; a saved scalar FD record is never sufficient.
                with slot(f'native FD coordinate {col} fraction {fraction}'):
                    h=fraction*scales[col];vals=[]
                    for sign in (-2,-1,1,2):
                        v=vector.copy();v[col]+=sign*h;vals.append(native_value(v,order)[0])
                    fd=(vals[0]-8*vals[1]+8*vals[2]-vals[3])/(12*h);err=abs(fd-jac[col])*scales[col]/den
                    item=dict(coordinate=col,fraction=fraction,step=h,values=vals,fd=fd,ad=float(jac[col]),scaled=float(err),native_cache_revalidated=True,node_weights_regenerated=True);atomic_json(dest,item);checks.append(item)
    assert all(sha(p)==h for p,h in identity.items())
    assert all(sha(p)==h for p,h in native.identity['files'].items())
    from direct_native_campaign import configuration_snapshot
    assert configuration_snapshot(native.genie,native.tune)==native.identity['configuration_namespace']
    for receipt in native.cache.glob('*.json'):
        r=json.loads(receipt.read_text());assert all(sha(p)==h for p,h in r['loaded_image_hashes'].items())
    atomic_json(out/'summary.json',dict(profile=a.profile,orders=summaries,finite_differences=checks,qualification='pilot only; refinement and independent review required'))

if __name__=='__main__':
    try:main()
    except Exception:
        print(traceback.format_exc(),flush=True);raise
