#!/usr/bin/env python3
"""Bounded named-Fit stationary nuclear outgoing-density pilot; no bins or XML promotion."""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_xsec as free,bosted_christy_nuclear as n,bosted_christy_nuclear_xsec as point,bosted_christy_nuclear_projection as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def load(meta):
 p={k:jnp.asarray(v) for k,v in (meta['response_parameters']|meta['free_parameters']).items()}
 p.update({k:jnp.asarray(v['value']) for k,v in meta['registry'].items() if k.startswith(point.MAP_PREFIXES)})
 c=free.Constants(r.Constants(**meta['constants']),**meta['cross_section_constants'])
 return p,c


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 tablefile=ROOT/'audit/full-port-execution-2026-10-31/bosted-christy/nuclear-source-v1/table-extraction.json';tabledata=json.loads(tablefile.read_text());assert sha(Path(tabledata['source']))==tabledata['source_sha256'];t=tabledata['tables'];tables=n.SmearingTables(*(jnp.asarray(t[k]) for k in ('fyp','xxp','fyd','avpz','avp2','fydf','avp2f')))
 paths=[GENIE/'src/Framework/Utils/KineUtils.cxx',GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.h',ROOT/'reference/bosted_christy_nuclear_projection.cxx',ROOT/'out/reference/bosted-christy-nuclear-projection-build-command.json']
 native=DirectCampaign(out,ROOT/'out/reference/bosted_christy_nuclear_projection',paths,genie=GENIE,timeout=120,native_profile='BostedChristyEMPXSec_Fit_nuclear_stationary_actual_mass_Tlctl_projection')
 source={p:sha(ROOT/p) for p in ('src/genie_diff_scanner/models/bosted_christy.py','src/genie_diff_scanner/models/bosted_christy_xsec.py','src/genie_diff_scanner/models/bosted_christy_nuclear.py','src/genie_diff_scanner/models/bosted_christy_nuclear_xsec.py','src/genie_diff_scanner/models/bosted_christy_projection.py','src/genie_diff_scanner/models/bosted_christy_nuclear_projection.py','scripts/validate_bosted_christy_nuclear_projection.py')};source[str(tablefile.relative_to(ROOT))]=sha(tablefile)
 targets=((2,1),(12,6),(40,18));matrix=[[a,z,hit,probe,10.,w,q,1] for a,z in targets for hit in (2112,2212) for probe in (11,-11) for w,q in ((1.08,.1),(1.13,.3),(1.3,.7),(1.7,2.))]
 gate=2e-10;signature=digest(dict(source=source,native=native.identity_hash,rows=matrix,gate=gate));checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,profiles=[]);assert saved['signature']==signature
 for mec in (False,True):
  with heavy('Bosted nuclear-projection native UseMEC='+str(mec)):data=native('Fit',matrix,{r.PREFIX+'UseMEC':int(mec)})
  meta=data[0];assert meta['use_mec']==mec;p,c=load(meta)
  for row,item in zip(matrix,data[1:]):
   assert item['actual_a']==row[0] and item['actual_z']==row[1] and item['actual_hit']==row[2] and item['probe_energy_rest']==row[4] and item['valid_process'] and item['valid_kinematics']
   for prefix,field,clip in zip(point.MAP_PREFIXES,('selected_kf','selected_removal','selected_p18'),(True,True,False)):
    assert float(n.selected_map(p,prefix,row[0],positive_clip=clip))==item[field]
  atomic_json(out/f'fixture-mec{int(mec)}.json',dict(rows=matrix,native=data,source_hashes=source))
  for a,z in targets:
   if any(x['mass_number']==a and x['use_mec']==mec for x in saved['profiles']):continue
   indices=[i for i,row in enumerate(matrix) if row[0]==a];rows=[matrix[i] for i in indices];expected=np.asarray([data[i+1]['projected_value'] for i in indices],float)
   e=jnp.asarray([row[4] for row in rows]);field=lambda key:jnp.asarray([data[i+1][key] for i in indices])
   with heavy(f'Bosted nuclear-projection pure A{a} UseMEC={mec}'):
    result=jax.jit(lambda pp:m.outgoing_density(pp,e,field('eprime'),field('cosine'),mass_number=a,charge=z,probe=11,use_mec=mec,constants=c,tables=tables,mass=field('hit_mass'),incident_mass=field('incident_mass'),final_mass=field('final_mass')))(p)
    value=np.asarray(result.value);scale=np.maximum(abs(expected),1e-20);error=float(np.max(abs(value-expected)/scale));record=dict(mass_number=a,charge=z,use_mec=mec,values=value.tolist(),native=expected.tolist(),value_status=np.asarray(result.value_status).tolist(),relative_error=error)
    atomic_json(out/'latest-values.json',record);assert np.isfinite(value).all() and np.isfinite(expected).all() and error<gate,(a,mec,error)
    saved['profiles'].append(record);atomic_json(checkpoint,saved);jax.clear_caches();print('Bosted nuclear projection',a,mec,'passed',error,flush=True)
 atomic_json(out/'summary.json',dict(state='passed_value_pilot_only',source_hashes=source,native_identity_hash=native.identity_hash,values=len(matrix)*2,maximum_relative=max(x['relative_error'] for x in saved['profiles']),gate=gate,scope='Named Fit stationary D/C12/Ar40 e-/e+ both hit species, UseMEC off/on, four WQ2 physical images; no XML derivative, outgoing bin or native integral qualification'))
if __name__=='__main__':main()
