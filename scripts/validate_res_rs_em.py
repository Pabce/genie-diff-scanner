"""Bounded native values for literal free RS EM, before XML promotion."""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_rs_em as m,res_weak
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
SOURCES=('src/genie_diff_scanner/models/res_rs_em.py','src/genie_diff_scanner/models/res_em.py','src/genie_diff_scanner/models/res_weak.py','src/genie_diff_scanner/models/maid_xsec.py','scripts/validate_res_rs_em.py')


def inputs(meta):
    c=m.Constants(**meta['constants'],masses=tuple(r['mass'] for r in meta['resonances']),widths=tuple(r['width'] for r in meta['resonances']))
    p={k:jnp.asarray(v,dtype=jnp.float64) for k,v in meta['parameters'].items()}
    return p,c,res_weak.normalization_counts(meta['parameters'],c)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    own=GENIE/'src/Physics/Resonance/XSection';paths=[own/f for f in ('ReinSehgalRESPXSec.cxx','ReinSehgalRESPXSec.h','RSHelicityAmplModelEMp.cxx','RSHelicityAmplModelEMn.cxx')]+[GENIE/'src/Framework/ParticleData/BaryonResUtils.cxx',GENIE/'src/Framework/Utils/BWFunc.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Utils/KineUtils.cxx',ROOT/'reference/res_rs_em.cxx',ROOT/'out/reference/res-rs-em-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/res_rs_em',paths,genie=GENIE,tune='G21_11m_00_000',native_profile='literal_RS_EM_free_fresh_normalization_no_nuclear_fold')
    rows=[[i,hit,probe,12. if abs(probe)==15 else 4.,w,q] for hit in (2212,2112) for probe in (11,-11,13,-13,15,-15) for i in range(18) for w,q in ((1.1,.05),(1.5,.3),(1.9,1.))]
    rows += [[0,hit,probe,e,1.3,q] for hit in (2212,2112) for probe in (11,-11,13,-13,15,-15) for e,q in ((.1,.2),(4.,0.),(4.,.001))]
    source={p:sha(ROOT/p) for p in SOURCES};gate=3e-11;signature=digest(dict(source=source,native=native.identity_hash,rows=rows,gate=gate));cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,groups=[]);assert saved['signature']==signature
    with heavy('literal RS EM native value pilot'):data=native('EM-NoPauliBlock',rows)
    meta=data[0];p,c,counts=inputs(meta);a=meta['actual'];pars=meta['parameters']
    for key,sourcekey in (('ma2','RES-Ma'),('mv2','RES-Mv'),('vud2','CKM-Vud')):assert a[key]==pars[sourcekey]**2
    for key,sourcekey in (('zeta','RES-Zeta'),('omega','RES-Omega'),('scale_em','RES-EM-XSecScale'),('scale_cc','RES-CC-XSecScale'),('scale_nc','RES-NC-XSecScale'),('wcut','Wcut')):assert a[key]==pars[sourcekey]
    assert abs(a['sin4w']-np.sin(pars['WeinbergAngle'])**4)<1e-15
    atomic_json(out/'fixture.json',dict(rows=rows,native=data,source_hashes=source,counts=counts))
    for hit in (2212,2112):
        for probe in (11,-11,13,-13,15,-15):
            group=f'{hit}:{probe}'
            if any(r['group']==group for r in saved['groups']):continue
            values=[];indices=[]
            with heavy('literal RS EM pure value '+group):
                for i in range(18):
                    ix=[k for k,row in enumerate(rows) if row[:3]==[i,hit,probe]];native_rows=[data[k+1] for k in ix]
                    assert all(v['assume_free'] and v['actual_a']==1 and v['actual_z']==int(hit==2212) and v['valid_process'] for v in native_rows)
                    ml={v['lepton_mass'] for v in native_rows};assert len(ml)==1
                    e,w,q=(jnp.asarray([rows[k][j] for k in ix]) for j in (3,4,5))
                    actual=m.density(p,e,w,q,hit=hit,probe=probe,lepton_mass=ml.pop(),resonance=i,counts=counts,constants=c,options=m.Options(**meta['options']))
                    assert np.all(np.asarray(actual.value_status)<=1),(group,i,np.asarray(actual.value_status))
                    values.extend(np.asarray(actual.value).tolist());indices.extend(ix)
                expected=np.asarray([data[k+1]['value'] for k in indices]);value=np.asarray(values);scale=np.maximum(abs(expected),max(np.max(abs(expected))*1e-10,1e-18));error=float(np.max(abs(value-expected)/scale))
                record=dict(group=group,indices=indices,value=values,native_scaled=error);atomic_json(out/'latest.json',record);assert np.isfinite(value).all() and error<gate,record
            saved['groups'].append(record);atomic_json(cp,saved);print('Literal RS EM value group saved',group,error,flush=True)
    atomic_json(out/'summary.json',dict(state='passed_bounded_literal_RS_EM_value_pilot_only',source_hashes=source,native_identity_hash=native.identity_hash,points=len(rows),groups=len(saved['groups']),maximum_scaled_value=max(g['native_scaled'] for g in saved['groups']),gate=gate,XML_derivatives_qualified=False,scope='Free p/n, all six charged-lepton signs/flavors,18 resonances; native density only, separate from C12 and MAID fallback composition.'))
if __name__=='__main__':main()
