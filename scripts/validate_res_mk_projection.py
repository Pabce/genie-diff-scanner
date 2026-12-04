#!/usr/bin/env python3
"""Native isobar-boost and pion-integrated outgoing-lepton projection checks."""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_mk as mk,res_mk_projection as projection
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from validate_res_mk import source_closure,inputs,ROOT,GENIE
from res_mk_validation_lock import heavy

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 build=json.loads((ROOT/'out/reference/res-mk-projection-build-receipt.json').read_text());assert build['source_sha256']==sha(ROOT/'reference/res_mk_projection.cxx') and build['binary_sha256']==sha(ROOT/'out/reference/res_mk_projection')
 sources=source_closure()+[ROOT/'reference/res_mk_projection.cxx',ROOT/'out/reference/res-mk-projection-build-command.json',GENIE/'src/Physics/Resonance/EventGen/SPPEventGenerator.cxx']
 native=DirectCampaign(out,ROOT/'out/reference/res_mk_projection',sources,genie=GENIE)
 cases=[(2,14,5.,1.45,.3),(4,14,5.,1.45,.3),(9,-14,5.,1.45,.3),(2,16,20.,1.45,.5),(2,12,5.,1.45,.3),(9,-12,5.,1.45,.3),(9,-16,20.,1.45,.5),(13,-14,5.,1.45,.3),(4,12,5.,1.45,.3),(13,-12,5.,1.45,.3),(4,16,5.,1.45,.3),(13,-16,5.,1.45,.3)]
 nodes,weights=np.polynomial.legendre.leggauss(64);rows=[[ch,pr,e,w,q,float(x),0.,3] for ch,pr,e,w,q in cases for x in nodes]
 with heavy('MK independent native boost/projection'):data=native('NoPauliBlock',rows)
 p,c,br=inputs(data[0]);keys=tuple(sorted(set(p['CC'])|set(p['NC'])));nominal={**p['CC'],**p['NC']};vector=jnp.array([nominal[k] for k in keys])
 source={str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__),ROOT/'src/genie_diff_scanner/models/res_mk.py',ROOT/'src/genie_diff_scanner/models/res_mk_projection.py']};signature=digest(dict(source=source,native_identity=native.identity_hash,rows=rows))
 path=out/'progress.json';saved=json.loads(path.read_text()) if path.exists() else dict(signature=signature,cases=[])
 if saved['signature']!=signature:raise ValueError('Projection source/input identity changed; choose fresh output')
 prior=json.loads((ROOT/'audit/full-port-execution-2026-10-31/weak-res/mk-angular-xml-v1/xml/fixtures.json').read_text());assert keys==tuple(prior['keys'])
 for i,(ch,probe,e,w,q) in enumerate(cases):
  if i<len(saved['cases']):print(f'Resume MK projection {i+1}/{len(cases)}',flush=True);continue
  current,_=mk.channel_info(ch,probe);mf=mk.LEPTON_MASSES[abs(probe)] if current=='CC' else 0.;group=data[1+i*64:1+(i+1)*64];ref=group[0];ep,cos=ref['projected_energy'],ref['projected_cosine']
  with heavy('MK projected density '+str(i+1)):
   mapped=projection.to_wq2(e,ep,cos,final_mass=mf,constants=c);np.testing.assert_allclose(np.array(mapped[:2]),[w,q],rtol=1e-11,atol=1e-13)
   jac=float(mapped[2]);np.testing.assert_allclose(jac,ref['inverse_jacobian_fd'],rtol=3e-7,atol=1e-15)
   inverse=projection.from_wq2(e,w,q,final_mass=mf,constants=c);np.testing.assert_allclose(np.asarray(inverse),[ep,cos],rtol=2e-12,atol=1e-14)
   def fn(v):return projection.density({k:v[keys.index(k)] for k in mk.parameter_keys(current)},e,ep,cos,channel=ch,probe=probe,constants=c,branching=br,pion_order=32)
   value=float(jax.jit(fn)(vector));expected=float(np.dot(weights,[r['value'] for r in group]))*jac;np.testing.assert_allclose(value,expected,rtol=2e-9,atol=1e-26)
   record=dict(channel=ch,probe=probe,energy=e,w=w,q2=q,eprime=ep,cosine=cos,jacobian=jac,native_inverse_jacobian_fd=ref['inverse_jacobian_fd'],value=value,native=expected)
   if i<4:
    grad=np.asarray(jax.jit(jax.jacfwd(fn))(vector));old=np.array(prior['jacobian'][32+i])*jac;scale=max(abs(expected),1e-25);error=float(np.max(abs(grad-old)*np.maximum(abs(np.asarray(vector)),1e-4)/scale));assert error<2e-9,(i,error)
    record.update(xml_jacobian=grad.tolist(),scaled_prior_native_xml_derivative_error=error)
   saved['cases'].append(record);atomic_json(path,saved);print(f'MK projection {i+1}/{len(cases)} passed; native relative {abs(value-expected)/abs(expected):.3g}',flush=True);jax.clear_caches()
 atomic_json(out/'summary.json',dict(state='passed',source_hashes=source,native_identity_hash=native.identity_hash,cases=saved['cases'],native_point_count=len(rows),xml_projection_cases=4,xml_keys=keys,units='GeV^-3 per free hit nucleon per dEprime dcos(theta_l)',scope='Open final-momentum point-density projection only; finite energy/solid-angle bins and nuclear boosts separate',measure='Native SPPEventGenerator isospin-mean nucleon mass; explicit pion-angle integration; divide by2pi for per-sr',full_P14_complete=False))

if __name__=='__main__':main()
