"""Pure all-charged value/projection bridge against immutable native fixtures."""
from pathlib import Path
import argparse,json,hashlib,gzip
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_nuclear as n,bosted_christy_xsec as free,bosted_christy_nuclear_xsec as nuclear,bosted_christy_projection as fp,bosted_christy_nuclear_projection as npj
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import sha,digest
from res_mk_validation_lock import heavy
from validate_bosted_christy_nuclear_xsec import load
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/bosted-christy'
SOURCES=('src/genie_diff_scanner/models/bosted_christy.py','src/genie_diff_scanner/models/bosted_christy_xsec.py','src/genie_diff_scanner/models/bosted_christy_nuclear.py','src/genie_diff_scanner/models/bosted_christy_nuclear_xsec.py','src/genie_diff_scanner/models/bosted_christy_projection.py','src/genie_diff_scanner/models/bosted_christy_nuclear_projection.py','scripts/validate_bosted_christy_charged_pure.py')
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 prior=BASE/'charged-native-pilot-v3';summary=json.loads((prior/'summary.json').read_text());assert summary['state']=='passed_native_only_selector_prerequisite'
 bridge=json.loads((BASE/'charged-selector-bridge-v1/source.json').read_text())
 for change in bridge['changes']:
  p=ROOT/change['path'];assert sha(p)==change['after_sha256'];assert p.read_text().replace(change['new_expression'],change['old_expression'])==(ROOT/change['before']).read_text()
 identity=json.loads((prior/'identity.json').read_text());assert digest(identity)==summary['native_identity_hash']
 for p,h in (identity['files']|identity['configuration_namespace']['files']).items():assert sha(Path(p))==h,p
 assert set(identity['configuration_namespace']['files'])=={str(p.resolve()) for root in identity['configuration_namespace']['roots'] for p in Path(root).glob('*.xml') if p.is_file()}
 payloads=[]
 for p in (prior/'cache').glob('*.json'):
  receipt=json.loads(p.read_text());assert p.stem==digest(receipt['request']) and receipt['request']['identity']==digest(identity);packed=p.with_suffix('.json.gz');assert sha(packed)==receipt['output_sha256'];data=json.loads(gzip.decompress(packed.read_bytes()));assert data==[json.loads(l) for l in (prior/receipt['attempt']/'native.jsonl').read_text().splitlines()]
  for path,h in receipt['loaded_image_hashes'].items():assert sha(Path(path))==h,path
  payloads.append(digest(data))
 tablefile=BASE/'nuclear-source-v1/table-extraction.json';td=json.loads(tablefile.read_text());assert sha(Path(td['source']))==td['source_sha256'];t=td['tables'];tables=n.SmearingTables(*(jnp.asarray(t[k]) for k in ('fyp','xxp','fyd','avpz','avp2','fydf','avp2f')))
 sources={p:sha(ROOT/p) for p in SOURCES};sources[str(tablefile.relative_to(ROOT))]=sha(tablefile)
 sig=digest(dict(sources=sources,native=summary['native_identity_hash']));cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=sig,groups=[]);assert saved['signature']==sig
 for mec in (False,True):
  fixture=json.loads((prior/f'fixture-mec{int(mec)}.json').read_text());rows=fixture['rows'];data=fixture['native'];assert digest(data) in payloads;meta=data[0];p,c=load(meta)
  fpkeys={r.PREFIX+k for k in (*r.RESPONSE_SCALARS,*free.FREE_SCALARS,*r.RESPONSE_VECTORS)};freep={k:v for k,v in p.items() if k in fpkeys}
  for a,z,hit,probe in sorted({tuple(row[:4]) for row in rows}):
   tag=f'{int(mec)}:{a}:{z}:{hit}:{probe}'
   if any(g['tag']==tag for g in saved['groups']):continue
   indices=[i for i,row in enumerate(rows) if row[:4]==[a,z,hit,probe]];selected=[data[i+1] for i in indices]
   e,w,q=(jnp.asarray([rows[i][k] for i in indices]) for k in (4,5,6));ep,ct=(jnp.asarray([v[k] for v in selected]) for k in ('eprime','cosine'));mi,mf,m=([v[k] for v in selected] for k in ('incident_mass','final_mass','hit_mass'));assert len(set(mi))==len(set(mf))==len(set(m))==1
   with heavy('Bosted all-charged pure point/projection '+tag):
    if a==1:
     value=free.density(freep,e,w,q,target_z=z,probe=probe,constants=c);projection=fp.outgoing_density(freep,e,ep,ct,target_z=z,probe=probe,constants=c,mass=m[0],incident_mass=mi[0],final_mass=mf[0])
    else:
     value=nuclear.density(p,e,w,q,mass_number=a,charge=z,probe=probe,use_mec=mec,constants=c,tables=tables);projection=npj.outgoing_density(p,e,ep,ct,mass_number=a,charge=z,probe=probe,use_mec=mec,constants=c,tables=tables,mass=m[0],incident_mass=mi[0],final_mass=mf[0])
    expected=np.array([v['value'] for v in selected]);expectedp=np.array([v['projected_value'] for v in selected]);v=np.asarray(value.value);pv=np.asarray(projection.value);assert np.all(np.asarray(value.value_status)<=1) and np.all(np.asarray(projection.value_status)<=1)
    point_error=float(np.max(abs(v-expected)/np.maximum(abs(expected),1e-20)));projection_error=float(np.max(abs(pv-expectedp)/np.maximum(abs(expectedp),1e-20)))
    assert point_error<2e-10 and projection_error<2e-10,(tag,point_error,projection_error)
   saved['groups'].append(dict(tag=tag,rows=indices,values=v.tolist(),projected_values=pv.tolist(),relative_point=point_error,relative_projection=projection_error));atomic_json(cp,saved);print('Bosted all-charged saved',len(saved['groups']),'/96',tag,flush=True)
 atomic_json(out/'summary.json',dict(state='passed_bounded_all_charged_point_projection_values',source_hashes=sources,native_identity_hash=summary['native_identity_hash'],points=384,groups=96,maximum_relative_point=max(g['relative_point'] for g in saved['groups']),maximum_relative_projection=max(g['relative_projection'] for g in saved['groups']),scope=summary['scope'].replace('Native WQ2 identity and physical-mass Jacobian only; no pure mu/tau entry-point, derivative, bin, total or Default/tune-routing qualification.','Pure point and physical-mass projection values only; XML transport/isolated proofs and bins/totals/Default/tune-routing qualification remain separate.')))
if __name__=='__main__':main()
