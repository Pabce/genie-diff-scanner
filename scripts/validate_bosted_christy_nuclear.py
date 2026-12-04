#!/usr/bin/env python3
"""Bounded developing nuclear Bosted owning-helper value pilot, no XSec promotion."""
import argparse,json,shutil
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_nuclear as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--seed-native',type=Path);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 tablefile=ROOT/'audit/full-port-execution-2026-10-31/bosted-christy/nuclear-source-v1/table-extraction.json';tables=json.loads(tablefile.read_text());assert sha(Path(tables['source']))==tables['source_sha256'];t=tables['tables']
 table=m.SmearingTables(*(jnp.asarray(t[k]) for k in ('fyp','xxp','fyd','avpz','avp2','fydf','avp2f')))
 paths=[GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.h',ROOT/'reference/bosted_christy_nuclear.cxx',ROOT/'out/reference/bosted-christy-nuclear-build-command.json']
 native=DirectCampaign(out,ROOT/'out/reference/bosted_christy_nuclear',paths,genie=GENIE,timeout=120,native_profile='BostedChristyEMPXSec_Fit_nuclear_deuterium_owning_helpers_only_no_XSec')
 if args.seed_native:
  seed=args.seed_native.resolve();assert digest(json.loads((seed/'identity.json').read_text()))==native.identity_hash
  for path in (seed/'cache').iterdir():
   dest=out/'cache'/path.name
   if path.is_file():
    if dest.exists():assert sha(dest)==sha(path)
    else:shutil.copy2(path,dest)
   elif path.is_dir():shutil.copytree(path,dest,dirs_exist_ok=True)
  atomic_json(out/'native-reuse.json',dict(source=str(seed),identity=native.identity_hash,processing_values_reused=False))
 source={p:sha(ROOT/p) for p in ('src/genie_diff_scanner/models/bosted_christy.py','src/genie_diff_scanner/models/bosted_christy_nuclear.py','scripts/validate_bosted_christy_nuclear.py')};source[str(tablefile.relative_to(ROOT))]=sha(tablefile)
 rows=[[a,z,2212,11,10.,w,q,0] for a,z in ((2,1),(12,6),(40,18)) for w,q in ((1.08,.1),(1.13,.3),(1.3,.7),(1.7,2.))]
 signature=digest(dict(source=source,native=native.identity_hash,rows=rows));checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,profiles=[]);assert saved['signature']==signature
 for mec in (False,True):
  if any(s['use_mec']==mec for s in saved['profiles']):continue
  with heavy('Bosted nuclear helper native UseMEC='+str(mec)):data=native('Fit',rows,{r.PREFIX+'UseMEC':int(mec)})
  meta=data[0];assert meta['use_mec']==mec;p={k:jnp.asarray(v) for k,v in (meta['response_parameters']|meta['free_parameters']).items()}
  p.update({k:jnp.asarray(v['value']) for k,v in meta['registry'].items() if k.startswith(('BostedChristy-SeparationE@','BostedChristy-FermiMomentum@','BostedChristy-p18@'))})
  c=r.Constants(**meta['constants']);alpha=meta['cross_section_constants']['alpha'];w=jnp.asarray([row[5] for row in rows]);q=jnp.asarray([row[6] for row in rows])
  kf=jnp.asarray([m.selected_map(p,'BostedChristy-FermiMomentum@Pdg=',row[0],positive_clip=True) for row in rows]);er=jnp.asarray([m.selected_map(p,'BostedChristy-SeparationE@Pdg=',row[0],positive_clip=True) for row in rows])
  for i,item in enumerate(data[1:]):assert float(kf[i])==item['selected_kf'] and float(er[i])==item['selected_removal'] and float(m.selected_map(p,'BostedChristy-p18@Pdg=',rows[i][0],positive_clip=False))==item['selected_p18']
  fixture=out/f'fixture-mec{int(mec)}.json';atomic_json(fixture,dict(rows=rows,native=data,source_hashes=source))
  results={}
  calculations={'smear_a':lambda:jnp.stack(m.smear_a(p,q,w,.5*kf,er,constants=c,tables=table,alpha=alpha),axis=-1),
   'smear_d_proton':lambda:jnp.stack(m.smear_d(p,q,w,constants=c,tables=table,alpha=alpha,is_deuterium=False,use_mec=mec),axis=-1),
   'smear_d_deuterium':lambda:jnp.stack(m.smear_d(p,q,w,constants=c,tables=table,alpha=alpha,is_deuterium=True,use_mec=mec),axis=-1),
   'mec2009':lambda:jnp.stack([m.mec2009(p,row[0],row[6],row[5]) for row in rows]),
   'emc':lambda:jnp.stack([m.emc(p,item['x'],row[0]) for row,item in zip(rows,data[1:])])}
  for name,fn in calculations.items():
   completed=out/f'mec{int(mec)}-{name}.json'
   if completed.exists():result=json.loads(completed.read_text());assert result['signature']==signature;results[name]=result;continue
   expected=np.asarray([item[name] for item in data[1:]],float)
   with heavy('Bosted nuclear helper pure '+name+' MEC='+str(mec)):
    value=np.asarray(jax.jit(fn)());assert np.isfinite(value).all() and np.isfinite(expected).all()
    scale=max(float(np.max(abs(expected))),1e-18);error=float(np.max(abs(value-expected))/scale)
    result=dict(signature=signature,value=value.tolist(),native=expected.tolist(),scaled_error=error);atomic_json(completed,result);assert error<2e-11,(name,error);results[name]=result;jax.clear_caches();print('Bosted nuclear helper',mec,name,'passed',error,flush=True)
  saved['profiles'].append(dict(use_mec=mec,maximum_scaled_error=max(v['scaled_error'] for v in results.values())));atomic_json(checkpoint,saved)
 atomic_json(out/'summary.json',dict(state='passed_value_pilot_only',source_hashes=source,native_identity_hash=native.identity_hash,rows=24,scalar_outputs=24*14,profiles=saved['profiles'],scope='Named Fit owning99/20/200-bin smearing, MEC2009/EMC helpers at A2/C12/Ar40 and four WQ2 points; no XML derivative or complete nuclear XSec/Integral qualification'))
if __name__=='__main__':main()
