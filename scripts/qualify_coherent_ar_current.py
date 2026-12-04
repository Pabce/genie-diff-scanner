#!/usr/bin/env python3
"""Two-step native coordinate FD for two regular direct AR C12 points."""
from pathlib import Path
import argparse,json
from validate_coherent_ar_dependencies import Slot
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);pilot=args.pilot.resolve()
 summary=json.loads((pilot/'summary.json').read_text());assert summary['passed']
 files=[Path(p) for p in summary['sources'] if p!=str(ROOT/'scripts/validate_coherent_ar_current.py')]+[Path(__file__)]
 identity=dict(sources={str(p):sha(p) for p in files},pilot_summary_sha256=sha(pilot/'summary.json'),fractions=[2e-5,1e-5],gate=3e-5)
 ip=out/'processing-identity.json'
 if ip.exists():assert json.loads(ip.read_text())==identity
 atomic_json(ip,identity)
 base=[json.loads((pilot/f'current-{cc}.json').read_text()) for cc in (0,1)]
 native_identity=json.loads((pilot/'identity.json').read_text())
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  import numpy as np
  from genie_diff_scanner.models import coherent_ar as m,coherent_ar_current as current,coherent_ar_nucleus as n,coherent_ar_eikonal as e
  from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
  native=DirectCampaign(out,ROOT/'out/reference/coherent_ar_current',list(native_identity['files']),genie=native_identity['genie'],timeout=180,native_profile=native_identity['native_profile'])
  assert native.identity==native_identity
  rule=gauss_legendre(128)
 records=[]
 for cc,record in enumerate(base):
  p=out/f'pure-{cc}.json'
  if p.exists():records.append(json.loads(p.read_text()));continue
  with Slot():
   header=record['header'];c=current.Constants(optical=e.Constants(**header['constants']),**header['current_constants']);ew=m.Electroweak(**header['electroweak']);meta=record['native_rows'][0];row=record['rows'][0]
   def fn(x):return m.density(*x,mass_number=12,charge=6,current='CC' if cc else 'NC',probe_sign=1,lepton_mass=meta['lepton_mass'],pion_mass=meta['pion_mass'],geometry=n.native_geometry(12),constants=c,electroweak=ew,normalization_rule=rule).value
   x=jnp.asarray(row[4:9]);print('AR full current coordinate AD',cc,flush=True);value,gradient=jax.jit(lambda x:(fn(x),jax.jacfwd(fn)(x)))(x);value=float(value);gradient=np.asarray(gradient);assert np.isfinite(gradient).all();np.testing.assert_allclose(value,record['pure'][0],rtol=3e-10)
   result=dict(row=row,value=value,gradient=gradient.tolist(),constants=header,metadata=meta);atomic_json(p,result);records.append(result);jax.clear_caches();print('AR full current AD saved',cc,flush=True)
 checks=[]
 for k,name in enumerate(('energy','lepton_energy','theta_lepton','theta_pion','relative_phi')):
  for fraction in identity['fractions']:
   p=out/f'fd-{name}-{fraction:.0e}.json'
   if p.exists():checks.append(json.loads(p.read_text()));continue
   with Slot():
    rows=[];steps=[]
    for record in records:
     h=max(abs(record['row'][4+k]),.1)*fraction;steps.append(h)
     for sign in (-1,1):row=list(record['row']);row[4+k]+=sign*h;rows.append(row)
    raw=native('AlvarezRusoCurrent',rows);fd=[];errors=[]
    for i,record in enumerate(records):
     derivative=(raw[2*i+2]['value']-raw[2*i+1]['value'])/(2*steps[i]);fd.append(derivative);errors.append(abs(derivative-record['gradient'][k])*max(abs(record['row'][4+k]),.1)/max(abs(record['value']),1e-20))
    result=dict(passed=max(errors)<identity['gate'],coordinate=name,fraction=fraction,steps=steps,native=fd,pure=[r['gradient'][k] for r in records],scaled_errors=errors)
    atomic_json(p,result);checks.append(result);print('AR direct-point native FD',name,fraction,max(errors),result['passed'],flush=True);assert result['passed']
 assert identity['sources']=={str(p):sha(p) for p in files}
 atomic_json(out/'summary.json',dict(passed=all(v['passed'] for v in checks),scope='Two explicit C12 E1 muon CC/NC direct fivefold points; five coordinate gradients at two steps; no XML/integral/full-tune closure',points=2,coordinate_checks=10,scalar_fd_comparisons=20,max_scaled_fd=max(max(v['scaled_errors']) for v in checks),native_new=native.calls,native_reused=native.cached,sources=identity['sources']))
if __name__=='__main__':main()
