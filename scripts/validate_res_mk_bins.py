#!/usr/bin/env python3
"""Bounded native-density comparison of massive two-branch MK outgoing bins."""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_mk as mk,res_mk_bins as bins
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from validate_res_mk import source_closure,inputs,ROOT,GENIE
from validate_res_mk_quadrature import heavy

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--orders',default='4,8');parser.add_argument('--gradients',action='store_true');args=parser.parse_args();orders=tuple(map(int,args.orders.split(',')));out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 build=json.loads((ROOT/'out/reference/res-mk-bins-build-receipt.json').read_text());assert build['source_sha256']==sha(ROOT/'reference/res_mk_bins.cxx') and build['binary_sha256']==sha(ROOT/'out/reference/res_mk_bins')
 sources=source_closure()+[ROOT/'reference/res_mk_bins.cxx',ROOT/'out/reference/res-mk-bins-build-command.json',GENIE/'src/Physics/Resonance/EventGen/SPPEventGenerator.cxx']
 native=DirectCampaign(out,ROOT/'out/reference/res_mk_bins',sources,genie=GENIE,timeout=180,native_profile='supported_MK_density_rectangular_outgoing_lepton_bin_mean_mass_both_massive_branches')
 cases=[dict(channel=2,probe=14,energy=5.,bin=[4.,4.3,.985,.999]),dict(channel=4,probe=14,energy=5.,bin=[4.,4.3,.985,.999]),dict(channel=2,probe=16,energy=5.,bin=[1.8,4.5,.998,.9995])]
 source={str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__),*[ROOT/'src/genie_diff_scanner/models'/('res_mk'+suffix+'.py') for suffix in ('','_bins','_projection_geometry','_panels')]]};signature=digest(dict(source=source,native_identity=native.identity_hash,cases=cases,overrides={'MK-WMax':1.55}))
 cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,rules={})
 if saved['signature']!=signature:raise ValueError('Source or input identity changed; preserve this pilot and choose a fresh output')
 for order in orders:
  rows=[[x['channel'],x['probe'],x['energy'],*x['bin'],order] for x in cases]
  with heavy('MK native outgoing-bin rule '+str(order)):data=native('NoPauliBlock',rows,{'MK-WMax':1.55})
  p,c,br=inputs(data[0]);keys=tuple(sorted(set(p['CC'])|set(p['NC'])));nominal={**p['CC'],**p['NC']};vector=jnp.array([nominal[k] for k in keys]);rule=saved['rules'].setdefault(str(order),[])
  for i,case in enumerate(cases):
   if i<len(rule) and (not args.gradients or 'jacobian' in rule[i]):print(f'Resume MK bin order{order} case{i+1}',flush=True);continue
   current,_=mk.channel_info(case['channel'],case['probe'])
   def fn(v):return bins.integral({k:v[keys.index(k)] for k in mk.parameter_keys(current)},case['energy'],*case['bin'],channel=case['channel'],probe=case['probe'],constants=c,branching=br,energy_order=order,cosine_order=order,pion_order=order)
   with heavy('MK outgoing-bin JAX rule '+str(order)+' case '+str(i+1)):
    started=time.monotonic();result=jax.jit(fn)(vector);value=float(result.value);expected=data[i+1]['value'];assert data[i+1]['finite'];np.testing.assert_allclose(value,expected,rtol=2e-7,atol=1e-27)
    record=dict(case=case,value=value,native=expected,topology_regular=bool(result.topology_regular),seconds=time.monotonic()-started,native_evaluations=data[i+1]['evaluations'])
    if args.gradients:
     jac=np.asarray(jax.jit(jax.jacfwd(lambda v:fn(v).value))(vector));assert np.all(np.isfinite(jac));record['jacobian']=jac.tolist()
    if i<len(rule):rule[i]=record
    else:rule.append(record)
    atomic_json(cp,saved);print(f'MK bin order{order} case{i+1}: {value:.12g}, native relative {abs(value-expected)/max(abs(expected),1e-25):.3g}, {record["seconds"]:.1f}s',flush=True);jax.clear_caches()
 refinement=[]
 for a,b in zip(orders[:-1],orders[1:]):
  for i in range(len(cases)):
   lo,hi=saved['rules'][str(a)][i],saved['rules'][str(b)][i];scale=max(abs(hi['value']),1e-25);r=dict(case=i,orders=[a,b],relative_value=abs(hi['value']-lo['value'])/scale)
   if 'jacobian' in lo and 'jacobian' in hi:r['scaled_gradient']=float(np.max(abs(np.array(hi['jacobian'])-np.array(lo['jacobian']))*np.maximum(abs(np.asarray(vector)),1e-4)/scale))
   refinement.append(r)
 atomic_json(out/'summary.json',dict(state='pilot_passed',source_hashes=source,native_identity_hash=native.identity_hash,cases=cases,orders=orders,refinement=refinement,xml_keys=keys,full_bin_qualified=False,units='GeV^-2 per free hit nucleon; integral over dEprime dcos(theta_l)'))

if __name__=='__main__':main()
