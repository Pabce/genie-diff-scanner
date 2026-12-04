#!/usr/bin/env python3
"""Bounded fresh-process QPM/Aivazis value and phase-space qualification."""
import argparse,fcntl,json,os,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Target,Current
from genie_diff_scanner.models import dis_general as dg,charm_dis as cd,dis_structure as ds,inelastic_phase_space as ps
from validate_dis_structure import source_files as structure_sources
ROOT=Path(__file__).resolve().parents[1];GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))


def source_files():
    paths=[p for p in structure_sources() if p.name not in ('dis_structure.cxx','dis_structure-build-command.json')]
    paths += [ROOT/'reference/dis_general.cxx',ROOT/'out/reference/dis_general-build-command.json']
    paths += [GENIE/'src'/p for p in ['Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/InitialState.cxx','Framework/Interaction/XclsTag.cxx','Framework/EventGen/XSecAlgorithmI.cxx','Physics/Charm/XSection/AivazisCharmPXSecLO.cxx','Physics/Charm/XSection/AivazisCharmPXSecLO.h','Framework/Conventions/Controls.h']]
    return paths


def resolve(meta,key,layers):
    for name in layers:
        if key in meta[name]:return float(meta[name][key]['value'])
    raise KeyError((key,layers))


def parameters(meta,model):
    charm={k:resolve(meta,k,['charm_registry','charm_pdf_registry','charm_base_pdf_registry']) for k in cd.KEYS}
    cp={k:resolve(meta,k,['charm_pdf_registry','charm_base_pdf_registry']) for k in ds.PDF_KEYS} if meta['charm_pdf_algorithm']=='genie::BYPDF' else {}
    if model=='CHARM':return dict(charm=charm,pdf=cp)
    sfmodel='BY' if meta['sf_algorithm']=='genie::BYStrucFunc' else 'QPM'
    return dict(xsec={k:resolve(meta,k,['registry','sf_registry','pdf_registry','base_pdf_registry']) for k in dg.KEYS},
        structure={k:resolve(meta,k,['sf_registry','pdf_registry','base_pdf_registry']) for k in ds.BASE_KEYS+(ds.BY_KEYS if sfmodel=='BY' else ())},
        pdf={k:resolve(meta,k,['pdf_registry','base_pdf_registry']) for k in ds.PDF_KEYS} if meta['pdf_algorithm']=='genie::BYPDF' else {},
        charm=charm,charm_pdf=cp)


def options(meta,model):
    c=meta['constants'];phase=ps.Constants(**meta['phase_constants'])
    if model=='CHARM':return dict(pdf_model=meta['charm_pdf_algorithm'].split('::')[-1],constants=cd.Constants(c['gf'],c['w_mass']),phase_space=phase)
    reg=meta['sf_registry'];get=lambda key:reg.get(key,{}).get('value',False)
    return dict(model='BY' if meta['sf_algorithm']=='genie::BYStrucFunc' else 'QPM',pdf_model=meta['pdf_algorithm'].split('::')[-1],
        charm_pdf_model=meta['charm_pdf_algorithm'].split('::')[-1],include_r=get('IncludeR'),include_nuclear=get('IncludeNuclMod'),use2016=get('Use2016Corrections'),charm_off=get('Charm-Prod-Off'),
        constants=dg.Constants(**c),phase_space=phase)


def predictor(grid,rows,raw,model):
    groups={}
    for i,(row,result) in enumerate(zip(rows,raw[1:])):
        t,h,p,c,e,x,y,q,sea,assume,nonuc,mass=row
        key=(t,h,p,c,q,sea,assume,nonuc,mass,result['lepton_mass'],result['em_q2_min'])
        groups.setdefault(key,[]).append((i,e,x,y))
    compiled=[]
    for key,items in groups.items():
        t,h,p,c,q,sea,assume,nonuc,mass,ml,cut=key
        opts=dict(target=Target(t,(t//10)%1000,(t//10000)%1000),hit_pdg=h,probe_pdg=p,current=(Current.EM,Current.CC,Current.NC)[c],mass=mass,lepton_mass=ml,
            hit_quark=(q,bool(sea)) if q else None,assume_free_nucleon=bool(assume),**options(raw[0],model))
        opts['phase_space']=opts['phase_space']._replace(em_q2_min=cut)
        if model=='QPM':opts['no_nuclear_correction']=bool(nonuc)
        kernel=cd.aivazis_dxy if model=='CHARM' else dg.qpm_dxy
        def build(opts,kernel):return jax.jit(jax.vmap(lambda p,e,x,y:kernel(grid,p,e,x,y,**opts),in_axes=(None,0,0,0)))
        a=np.asarray(items);compiled.append((a[:,0].astype(int),jnp.array(a[:,1]),jnp.array(a[:,2]),jnp.array(a[:,3]),build(opts,kernel)))
    def fn(p):
        output=jnp.zeros(len(rows),dtype=jnp.float64)
        for indices,e,x,y,compiled_fn in compiled:output=output.at[indices].set(compiled_fn(p,e,x,y))
        return output
    return fn


def phase_check(rows,raw,model):
    c=ps.Constants(**raw[0]['phase_constants']);values=[]
    for row,result in zip(rows,raw[1:]):
        t,h,p,current,e,x,y,q,sea,assume,nonuc,mass=row
        phase=c._replace(em_q2_min=result['em_q2_min'])
        lo,hi,qlo,qhi,above=ps.dis_limits(e,mass,result['lepton_mass'],result['w'],current=(Current.EM,Current.CC,Current.NC)[current],charm=model=='CHARM',constants=phase)
        values.append([float(v) for v in (lo,hi,qlo,qhi)])
        supported=bool(ps.dis_supported(e,mass,result['lepton_mass'],result['w'],result['q2'],current=(Current.EM,Current.CC,Current.NC)[current],charm=model=='CHARM',constants=phase))
        if supported!=result['valid_kinematics']:raise AssertionError(('Phase support mismatch',row,result,values[-1]))
    expected=np.array([r['phase'] for r in raw[1:]])
    np.testing.assert_allclose(values,expected,rtol=2e-12,atol=2e-12)
    return float(np.max(abs(np.asarray(values)-expected)))


def pilot_rows(model):
    rows=[]
    branches=[(1000010010,2212,14,1),(1000000010,2112,-14,1),(1000060120,2212,16,1),(1000180400,2112,-16,1),(1000260560,2212,12,2),(1000010020,2112,-12,2)]
    if model=='QPM':branches += [(1000060120,2212,11,0),(1000260560,2112,-13,0),(1000822080,2212,15,0)]
    for t,h,p,c in branches:
        for e,x,y in [(2.,.2,.4),(10.,.21,.53),(100.,.063,.65),(10000.,.35,.8),(1.,0.,.3),(10.,.2,0.)]:
            rows.append([t,h,p,c,e,x,y,0,0,0,0,.938272081 if h==2212 else .939565413])
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);native=DirectCampaign(out,ROOT/'out/reference/dis_general',source_files(),genie=GENIE)
    grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'));summaries=[]
    for model in ('CHARM','QPM'):
        rows=pilot_rows(model);raw=native(model,rows);p=parameters(raw[0],model)
        phase_error=phase_check(rows,raw,model);fn=predictor(grid,rows,raw,model);actual=np.asarray(fn(p));expected=np.array([r['value'] for r in raw[1:]])
        atomic_json(out/(model+'-comparison.json'),dict(rows=rows,meta=raw[0],native_rows=raw[1:],parameters=p,standalone=actual.tolist()))
        np.testing.assert_allclose(actual,expected,rtol=5e-10,atol=1e-28)
        item=dict(model=model,points=len(rows),maximum_scaled_error=float(np.max(abs(actual-expected)/np.maximum(abs(expected),1e-25))),phase_max_absolute_error=phase_error)
        summaries.append(item);atomic_json(out/'progress.json',summaries);print(json.dumps(item),flush=True)
    sources=[Path(__file__),ROOT/'src/genie_diff_scanner/models/dis_general.py',ROOT/'src/genie_diff_scanner/models/charm_dis.py',ROOT/'src/genie_diff_scanner/models/inelastic_phase_space.py',ROOT/'src/genie_diff_scanner/models/dis_structure.py']
    atomic_json(out/'summary.json',dict(passed=True,profiles=summaries,native_identity=native.identity_hash,production_identity={str(p.relative_to(ROOT)):sha(p) for p in sources},scope='Initial differential/support pilot only; XML derivatives, full domain matrix and integrals pending'))
    print('Native DIS/charm pilot complete',flush=True)

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('DIS/charm pilot waiting for shared slot',flush=True);time.sleep(15)
        main()
