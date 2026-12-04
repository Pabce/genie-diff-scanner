#!/usr/bin/env python3
"""Bounded finite-target-mass Berger–Sehgal point/response pilot; no total promotion."""
from pathlib import Path
import argparse,json,time
from direct_native_campaign import DirectCampaign,sha
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
NATIVE_SOURCES=('Physics/Coherent/XSection/BergerSehgalFMCOHPiPXSec2015.cxx','Physics/Coherent/XSection/COHXSec.cxx','Framework/Utils/HadXSUtils.cxx','Framework/Utils/HadXSUtils.h','Framework/EventGen/XSecAlgorithmI.cxx','Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/Interaction.cxx','Framework/Interaction/Kinematics.cxx','Framework/Interaction/InitialState.cxx','Framework/Interaction/Target.cxx','Framework/Utils/KineUtils.cxx','Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Conventions/Constants.h','Framework/Conventions/Controls.h','Framework/Conventions/Units.h')
def campaign(out):
 paths=[ROOT/'reference/coherent_bs_fm.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/coherent-bs-fm-build-command.json']+[GENIE/'src'/p for p in NATIVE_SOURCES]
 return DirectCampaign(out,ROOT/'out/reference/coherent_bs_fm',paths,genie=GENIE,timeout=180,native_profile='direct_BergerSehgalFMCOHPiPXSec2015;Q2_y_inputs_UpdateXFromQ2Y_nuclear_mass;explicit_t_and_recoil_pion_energy;finite_target_mass_BS')
def portable_pion_data():
 # Source facts from pinned Framework/Utils/HadXSUtils.cxx:96–246.
 # These are explicit low-level input coefficients, not runtime callbacks.
 fit=dict(amplitude=[1.,1.9,.27,.34,.75,1.7],mass=[1.232,1.98,1.7,1.52,1.69],width=[.15,.6,.27,.10,.140],delta_scale=6.,unit_factor=.3892,total_plus=[1.,.86,.7],total_minus=[.94,.65,.61],elastic_plus=[1.,.411],elastic_minus=[.275,.268,.281],background_total_plus=[.834,1.77,0.],background_total_minus=[17.8,6.22,-3.1],background_elastic_minus=[11.83,-3.39,0.],high_threshold=[1.9,1.2,1.9,1.5],high_constant=[20.1,21.64,2.38,3.4],high_inverse=[15.4,17.29,17.55,11.35])
 # Read the exact source arrays into the portable fixture; no data file is
 # accessed by production. Array topology/values remain explicit JAX inputs.
 import re
 source=(GENIE/'src/Framework/Utils/HadXSUtils.cxx').read_text();table={}
 for name,key in [('binedges','kinetic_energy'),('parones','amplitude'),('partwos','slope'),('factors','factor')]:
  match=re.search(r'double '+name+r'\[13\]\s*=\s*\{([^}]+)\}',source);assert match;table[key]=[float(x.strip()) for x in match.group(1).split(',')];assert len(table[key])==13
 return dict(fit=fit,nucleus_table=table,source_sha256=sha(GENIE/'src/Framework/Utils/HadXSUtils.cxx'))
def inputs(header,data):
 import jax.numpy as jnp
 from genie_diff_scanner.models import coherent_bs as m
 p={k:jnp.asarray(header['registry'][k]['value'],dtype=jnp.float64) for k in m.PARAMETER_KEYS};c=m.Constants(**header['constants']);fit=m.PionNucleonFit(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in data['fit'].items()});table=m.PionNucleusTable(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in data['nucleus_table'].items()})
 return p,c,fit,table
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 paths=[Path(__file__),ROOT/'src/genie_diff_scanner/models/coherent_bs_fm.py',ROOT/'src/genie_diff_scanner/models/coherent_rs.py',ROOT/'src/genie_diff_scanner/models/coherent_bs.py',ROOT/'reference/coherent_bs_fm.cxx'];sources={str(p.relative_to(ROOT)):sha(p) for p in paths};ip=out/'sources.json'
 if ip.exists():assert json.loads(ip.read_text())==sources
 atomic_json(ip,sources);data=portable_pion_data();atomic_json(out/'pion-inputs.json',data)
 with Slot():
  import jax
  jax.config.update('jax_enable_x64',True)
  import jax.numpy as jnp
  import numpy as np
  from genie_diff_scanner.models import coherent_bs_fm as m
  native=campaign(out)
 rows=[[target,pdg,cc,e,q,y,t,0] for target in (1000060120,1000180400) for cc in (0,1) for pdg in (12,-12,14,-14,16,-16) for e,q,y in ((1.,.02,.3),(3.,.1,.4),(5.,.2,.4),(5.,.4,.1)) for t in (.005,.05,.2,.5)]
 records=[]
 for rs in (False,True):
  path=out/f'response-{int(rs)}.json'
  if path.exists():records.append(json.loads(path.read_text()));print('Resume BS response',rs,flush=True);continue
  with Slot():
   assert sources=={str(p.relative_to(ROOT)):sha(p) for p in paths};print('BS point native profile',rs,len(rows),'rows',flush=True);raw=native('BergerSehgalFM',rows,{'model::COH-UseRSPionXSec':int(rs)});assert raw[0]['registry']['COH-UseRSPionXSec']['value']==rs;p,c,fit,table=inputs(raw[0],data);values=[];statuses=[]
   for target in (1000060120,1000180400):
    for cc in (0,1):
     selected=[(row,r) for row,r in zip(rows,raw[1:]) if row[0]==target and row[2]==cc];e=jnp.asarray([row[3] for row,r in selected]);q=jnp.asarray([row[4] for row,r in selected]);y=jnp.asarray([row[5] for row,r in selected]);tt=jnp.asarray([row[6] for row,r in selected]);mt=jnp.asarray([r['target_mass'] for row,r in selected]);ml=jnp.asarray([r['lepton_mass'] for row,r in selected]);fn=jax.jit(lambda ee,qq,yy,ttt,mtt,mll:m.density(p,ee,qq,yy,ttt,mass_number=(target//10)%1000,target_mass=mtt,lepton_mass=mll,current='CC' if cc else 'NC',use_rs_pion_xsec=rs,fit=fit,nucleus_table=table,constants=c));result=fn(e,q,y,tt,mt,ml);values.extend(np.asarray(result.value).tolist());statuses.extend(np.asarray(result.value_status).tolist());jax.clear_caches()
   expected=np.asarray([r['value'] for r in raw[1:]]);values=np.asarray(values);positive=expected>0;relative=float(np.max(abs(values[positive]-expected[positive])/expected[positive]));passed=bool(np.allclose(values,expected,rtol=3e-11,atol=1e-30) and max(statuses)<=1)
   record=dict(passed=passed,use_rs_pion_xsec=rs,rows=rows,pure=values.tolist(),native=expected.tolist(),statuses=statuses,header=raw[0],metadata=raw[1:],max_relative=relative,positive=int(sum(positive)));atomic_json(path,record);records.append(record);print('BS point comparison',rs,relative,passed,flush=True);assert passed
 atomic_json(out/'summary.json',dict(passed=True,qualified=False,scope='Non-FM Berger–Sehgal explicit-t point density pilot only; no XML derivatives or total qualification yet',sources=sources,points=len(rows)*2,profiles=[{k:r[k] for k in ('use_rs_pion_xsec','max_relative','positive')} for r in records],native_new=native.calls,native_reused=native.cached,seconds=time.monotonic()-start))
if __name__=='__main__':main()
