#!/usr/bin/env python3
"""All represented XML coordinates of the explicit physical RES parent profile."""
import argparse,json,time
from pathlib import Path
from direct_native_campaign import sha
from validate_coherent_ar_dependencies import Slot
from validate_res_linear import campaign,parameters,constants,check_overrides,ROOT
from genie_diff_scanner.inventory.native import atomic_json


def manifest(p):
    result=[dict(key=f'parent:LinearCoefficients-{i}',path=['coefficients',i],nominal=float(v)) for i,v in enumerate(p['coefficients'])]
    for side,native_side in [('normalization_widths','shared'),('rs','rs'),('brs','brs'),('helicity','helicity')]:
        for key,value in sorted(p.get(side,{}).items()):result.append(dict(key=native_side+':'+key,path=[side,key],nominal=float(value)))
    return result


def unpack(vector,items):
    import jax.numpy as jnp
    p={}
    for item,v in zip(items,vector):
        side,key=item['path'];p.setdefault(side,{})[key]=v
    p['coefficients']=jnp.stack([p['coefficients'][i] for i in range(2)])
    return p


def function(rows,items,c,counts,current):
    import jax.numpy as jnp
    from genie_diff_scanner.models import res_linear as m
    groups=[]
    for key in dict.fromkeys(tuple(row[:4]) for row in rows):
        idx=[i for i,row in enumerate(rows) if tuple(row[:4])==key]
        groups.append((key,idx,[jnp.asarray([rows[i][k] for i in idx],dtype=jnp.float64) for k in (4,5,6)]))
    def fn(vector):
        p=unpack(vector,items);out=jnp.zeros(len(rows),dtype=jnp.float64)
        for (res,cc,hit,probe),idx,(e,w,q) in groups:
            value=m.density(p,e,w,q,current=current,probe=probe,hit=hit,resonance=res,
                            counts=counts,constants=c,normalise=True).total
            out=out.at[jnp.asarray(idx)].set(value)
        return out
    return fn


def mesh_signature(p,c,counts):
    """Count cells and pion-interface panel membership, not frozen values."""
    from genie_diff_scanner.models import res_weak as rs,res_em
    import math
    assert rs.normalization_counts(p,c)==tuple(counts)
    threshold=(c.proton_mass+c.neutron_mass)/2+c.neutral_pion_mass
    return [math.floor((threshold-.001)/(mass+p[rs.WIDTH_KEYS[ir]]*width-.001)*(n-1))
            for mass,width,ir,n in zip(c.masses,c.widths,res_em.INDEX,counts)]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/'scripts/validate_res_linear.py',ROOT/'scripts/direct_native_campaign.py',ROOT/'scripts/validate_coherent_ar_dependencies.py']
    paths += [ROOT/'src/genie_diff_scanner'/p for p in ('models/res_linear.py','models/res_weak.py','models/res_bskln.py','models/res_em.py',
        'models/res_weak_helicity.py','models/free_weak.py','models/native_dispatch.py','core/contracts.py','numerics/cubic.py')]
    profile=dict(sources={str(p):sha(p) for p in paths},value_gate=3e-10,fd_gate=3e-5,
        width_fractions=[2.5e-6,6.25e-7],other_fractions=[1e-4,2.5e-5],coefficient_profile=[.7,1.3],normalise=True,
        scope='Two explicit normalized physical RESXSec CC/NC profiles, stationary signed muon free hits; shared three-width and NC-angle bindings; point density only')
    ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==profile
    atomic_json(ip,profile)
    with Slot():
        import jax
        jax.config.update('jax_enable_x64',True)
        import jax.numpy as jnp
        import numpy as np
        from genie_diff_scanner.models import res_weak as rs,res_linear as m
        native=campaign(out)
    base_overrides={'parent:Normalise':1,'parent:LinearCoefficients-0':.7,'parent:LinearCoefficients-1':1.3}
    completed=[]
    for current in ('CC','NC'):
        folder=out/current;folder.mkdir(exist_ok=True)
        rows=[[r,int(current=='NC'),hit,probe,5.,w,q,0] for r in (0,1,8,15)
              for hit,probe in ((2112,14),(2212,-14)) for w,q in ((1.23,.2),(1.55,.55))]
        with Slot():
            raw=native('RESXSec',rows,base_overrides);h=raw[0];check_overrides(h,base_overrides)
            p=parameters(h,current);items=manifest(p);c=constants(h);pr,_=m.child_parameters(p,current=current)
            counts=rs.normalization_counts(pr,c);signature=mesh_signature(pr,c,counts)
            vector=jnp.asarray([i['nominal'] for i in items],dtype=jnp.float64)
            fn=function(rows,items,c,counts,current);compiled=jax.jit(fn)
            fixture=dict(rows=rows,header=h,parameters=p,manifest=items,counts=counts,mesh_signature=signature)
            fp=folder/'fixture.json'
            if fp.exists():assert json.loads(fp.read_text())==fixture
            atomic_json(fp,fixture)
            npz=folder/'nominal.npz';meta=folder/'nominal.json'
            if npz.exists():
                rec=json.loads(meta.read_text());assert rec['sha256']==sha(npz) and rec['fixture_sha256']==sha(fp)
                with np.load(npz) as a:value,jac=a['value'],a['jacobian'];np.testing.assert_array_equal(a['coordinates'],vector)
                print('RES saved complete XML Jacobian reused',current,len(items),flush=True)
            else:
                print('RES compiling XML Jacobian',current,len(items),'coordinates',flush=True)
                value,jac=map(np.asarray,jax.jit(lambda x:(fn(x),jax.jacfwd(fn)(x)))(vector))
                np.savez(npz,value=value,jacobian=jac,coordinates=np.asarray(vector))
                atomic_json(meta,dict(sha256=sha(npz),fixture_sha256=sha(fp)))
            want=np.asarray([r['value'] for r in raw[1:]]);scales=np.maximum(abs(want),1e-28)
            value_error=float(np.max(abs(value-want)/scales));assert value_error<profile['value_gate']
            assert jac.shape==(len(rows),len(items)) and np.isfinite(jac).all()
            checks=[]
        # Bounded batches amortize queue handoff; no more than three coordinates
        # or fifteen seconds of completed short work per slot.
        pending=list(enumerate(items));cursor=0
        while cursor<len(pending):
            with Slot():
                started=time.monotonic();batch=0
                while cursor<len(pending) and batch<3 and (batch==0 or time.monotonic()-started<15):
                    col,item=pending[cursor];path=folder/f'fd-{col:02d}.json';scale=max(abs(item['nominal']),.1)
                    fractions=profile['width_fractions'] if item['path'][0]=='normalization_widths' else profile['other_fractions']
                    steps=[]
                    for fraction in fractions:
                        step=fraction*scale;values=[];native_rows=[];headers=[];pure_values=[]
                        for sign in (-1,1):
                            v=item['nominal']+sign*step;changed=base_overrides|{item['key']:v}
                            result=native('RESXSec',rows,changed);check_overrides(result[0],changed)
                            pp=parameters(result[0],current);pp0,_=m.child_parameters(pp,current=current)
                            assert mesh_signature(pp0,c,counts)==signature
                            assert [r['child_kinematic_support'] for r in result[1:]]==[r['child_kinematic_support'] for r in raw[1:]]
                            values.append(np.asarray([r['value'] for r in result[1:]]));native_rows.append(result[1:]);headers.append(result[0])
                            pure_values.append(np.asarray(compiled(vector.at[col].set(v))))
                        fd=(values[1]-values[0])/(2*step)
                        fd_error=float(np.max(abs(fd-jac[:,col])*scale/scales))
                        perturbed_error=max(float(np.max(abs(a-b)/scales)) for a,b in zip(pure_values,values))
                        check=dict(step=step,native_fd=fd.tolist(),scaled_error=fd_error,perturbed_value_error=perturbed_error,
                                   passed=bool(fd_error<profile['fd_gate'] and perturbed_error<profile['value_gate']))
                        steps.append(check)
                        assert check['passed'],(current,item['key'],step,fd_error,perturbed_error)
                    record=dict(key=item['key'],column=col,nominal=item['nominal'],steps=steps,nonzero_ad_count=int(np.count_nonzero(jac[:,col])))
                    if path.exists():assert json.loads(path.read_text())==record
                    else:atomic_json(path,record)
                    checks.append(record);cursor+=1;batch+=1
                    atomic_json(folder/'progress.json',dict(completed=cursor,total=len(items),last=item['key']))
                    print('RES XML coordinate passed',current,cursor,'/',len(items),item['key'],max(s['scaled_error'] for s in steps),flush=True)
        summary=dict(passed=True,current=current,rows=len(rows),coordinates=len(items),two_step_checks=sum(len(x['steps']) for x in checks),
                     max_native_fd=max(s['scaled_error'] for x in checks for s in x['steps']),max_value_error=value_error,
                     local_zero_columns=[x['key'] for x in checks if not x['nonzero_ad_count']],fixture_sha256=sha(fp),nominal_sha256=sha(npz))
        atomic_json(folder/'summary.json',summary);completed.append(summary)
    assert profile['sources']=={str(p):sha(p) for p in paths}
    atomic_json(out/'summary.json',dict(passed=True,profiles=completed,scope=profile['scope'],native_identity=native.identity_hash,
        processing_identity=sha(ip),native_calls=native.calls,native_cached=native.cached,
        coordinates=sum(x['coordinates'] for x in completed),two_step_checks=sum(x['two_step_checks'] for x in completed),
        max_native_fd=max(x['max_native_fd'] for x in completed),total_qualification=False))
    print('RES physical parent all represented XML coordinates passed',flush=True)

if __name__=='__main__':main()
