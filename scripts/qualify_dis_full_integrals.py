#!/usr/bin/env python3
"""Refine full fresh-DIS density integrals and native XML finite differences.

Each rule/vector is immutable and resumable. The shared heavy lock is released
between control coordinates so other family campaigns can make progress.
"""
import argparse
import fcntl
import json
import sys
import threading
import time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Current,Target
from genie_diff_scanner.models import dis_integrals as geometry,dis_native_total_integrals as integral
from genie_diff_scanner.inventory.native import atomic_json
from validate_dis_general import ROOT,GENIE,source_files,parameters,options
from direct_native_campaign import DirectCampaign,sha,digest
from archive_direct_raw import archive_completed


class Slot:
    def __enter__(self):
        self.file=(ROOT/'out/full-port-heavy.lock').open('a+')
        print('Full DIS qualification waiting for shared slot',flush=True)
        fcntl.flock(self.file,fcntl.LOCK_EX)
    def __exit__(self,*args):
        fcntl.flock(self.file,fcntl.LOCK_UN);self.file.close()
        # Darwin flock does not guarantee queued waiters priority over immediate
        # reacquisition. Give already-blocking family workers a real handoff.
        time.sleep(2.)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--current',choices=('CC','NC','EM'),default='CC')
    ap.add_argument('--columns',nargs='*')
    ap.add_argument('--compact-native',action='store_true')
    ap.add_argument('--reuse',type=Path)
    ap.add_argument('--oracle-bridge',type=Path)
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    with Slot():
        paths=[p for p in source_files() if p.name not in ('dis_general.cxx','dis_general-build-command.json')]
        oracle='dis_density_batch' if args.compact_native else 'dis_total_contract'
        paths += [ROOT/f'reference/{oracle}.cxx',ROOT/f'out/reference/{oracle}-build-command.json',ROOT/'scripts/direct_native_campaign.py']
        paths += [GENIE/'src'/p for p in ('Physics/XSectionIntegration/GSLXSecFunc.cxx','Framework/Utils/XSecSplineList.cxx')]
        native=DirectCampaign(out,ROOT/f'out/reference/{oracle}',paths,genie=GENIE,timeout=240,
            native_profile='fresh_process_explicit_skip_process_and_no_nuclear_bits; optional_fresh_DISXSec_total')
        processing_paths=[Path(__file__),ROOT/'scripts/archive_direct_raw.py']+[ROOT/'src/genie_diff_scanner/models'/n for n in (
            'dis_native_total_integrals.py','dis_native_total.py','dis_integrals.py','dis_general.py',
            'charm_dis.py','dis_structure.py','inelastic_phase_space.py')]
        # Lock imported scientific helpers as well as the explicit entry points.
        # The GRV triangle topology is a separate portable model asset, not a
        # Python module and not part of the external LHgrid file's checksum.
        processing_paths += [Path(module.__file__) for name,module in tuple(sys.modules.items())
            if name.startswith('genie_diff_scanner') and getattr(module,'__file__',None)
            and str(module.__file__).endswith('.py')]
        processing_paths.append(ROOT/'src/genie_diff_scanner/assets/grv98_root640_topology.json')
        processing_paths=sorted(set(processing_paths))
        processing={str(p.relative_to(ROOT)):sha(p) for p in processing_paths}
        current=getattr(Current,args.current);number={'EM':0,'CC':1,'NC':2}[args.current]
        probe=11 if current==Current.EM else 14;e=10.;m=.938272081
        base=[1000060120,2212,probe,number,e,.12,.6,0,0,0,1,m,1,0]
        overrides={'sf:PDF-Q2min':.91,'pdf:PDF-Q2min':.86}
        raw=native('QPM',[base],overrides);p=parameters(raw[0],'QPM')
        detailed=raw;metadata_identity=None
        if args.compact_native:
            metadata_paths=[Path(str(path).replace('/dis_density_batch.cxx','/dis_total_contract.cxx').replace('/dis_density_batch-build-command.json','/dis_total_contract-build-command.json')) for path in paths]
            metadata=DirectCampaign(out/'metadata',ROOT/'out/reference/dis_total_contract',metadata_paths,genie=GENIE,
                native_profile='single_row_metadata_for_compact_fresh_DIS_density; explicit_skip_and_no_nuclear_bits')
            detailed=metadata('QPM',[base],overrides);metadata_identity=metadata.identity_hash
            assert parameters(detailed[0],'QPM')==p
            np.testing.assert_array_equal(raw[1]['value'],detailed[1]['value'])
        opts=dict(target=Target(1000060120,12,6),hit_pdg=2212,probe_pdg=probe,current=current,
            mass=m,nucleon_mass=m,lepton_mass=detailed[1]['lepton_mass'],**options(raw[0],'QPM'))
        opts['phase_space']=opts['phase_space']._replace(em_q2_min=detailed[1]['em_q2_min'])
        geom={k:opts[k] for k in ('mass','nucleon_mass','lepton_mass','current','phase_space','model','pdf_model','charm_pdf_model','charm_off')}
        grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'))
        identity=dict(sources=processing,parameters=p,current=args.current,energy=e,native_identity=native.identity_hash,
            rules={'coarse':[16,8,12],'fine':[24,12,24]},value_gate=3e-7,gradient_gate=5e-5,native_fd_gate=3e-5)
        previous=None;reused=[]
        if args.reuse:
            previous=json.loads((args.reuse/'processing-identity.json').read_text())
            previous_source=previous['sources'];validator='scripts/qualify_dis_full_integrals.py'
            assert sha(args.reuse/'validator.py')==previous_source[validator]
            assert {k:v for k,v in previous_source.items() if k!=validator}=={k:v for k,v in processing.items() if k!=validator}
            assert {k:v for k,v in previous.items() if k not in ('sources','native_identity')}=={k:v for k,v in identity.items() if k not in ('sources','native_identity')}
            if previous['native_identity']!=native.identity_hash:
                assert args.oracle_bridge is not None,'Changed native adapter requires a separately reviewed equivalence bridge'
                bridge=json.loads(args.oracle_bridge.read_text())
                assert bridge['passed'] and bridge['all_values_equal']
                assert bridge['old_native_identity']==previous['native_identity']
                assert bridge['new_binary_sha256']==sha(ROOT/f'out/reference/{oracle}')
                identity['oracle_bridge']={'path':str(args.oracle_bridge.resolve()),'sha256':sha(args.oracle_bridge)}
            identity['previous_evidence']={'path':str(args.reuse.resolve()),'processing_identity':digest(previous)}
        if metadata_identity is not None:identity['metadata_identity']=metadata_identity
        identity_hash=digest(identity);ip=out/'processing-identity.json'
        if ip.exists():assert json.loads(ip.read_text())==identity,'Processing/profile drift'
        atomic_json(ip,identity)
        fns={};nodes={};valuegrad={}
        for label,rule in identity['rules'].items():
            qo,xo,panels=rule
            def build(qo,xo,panels):
                fn=lambda par:integral.integral(grid,par,e,q_order=qo,x_order=xo,log_panels=panels,**opts)
                def nodefn(par):
                    splits=integral.threshold_splits(par,e,**geom)
                    return geometry.nodes(grid,par,e,family='QPM',q_order=qo,x_order=xo,log_panels=panels,
                        q2_splits=splits,em_charm_subtraction=current==Current.EM,**geom)
                return jax.jit(fn),jax.jit(nodefn),jax.jit(jax.value_and_grad(fn))
            fns[label],nodes[label],valuegrad[label]=build(qo,xo,panels)

        def compute(label,par,changes,tag,gradient=False):
            checkpoint=out/(tag+'.json')
            request=dict(identity=identity_hash,rule=label,parameters=par,overrides=changes,gradient=gradient)
            if checkpoint.exists():
                result=json.loads(checkpoint.read_text());assert result['request']==request
                print('Resume full DIS vector '+tag,flush=True);return result
            if previous and (args.reuse/(tag+'.json')).exists():
                prior=args.reuse/(tag+'.json');result=json.loads(prior.read_text())
                assert result['request']==dict(request,identity=digest(previous))
                assert np.isfinite(result['value']) and np.isfinite(result['native'])
                item={'path':str(prior.resolve()),'sha256':sha(prior),'request_identity':digest(previous)}
                reused.append(item);atomic_json(out/'reused-vectors.json',reused)
                print('Reuse verified previous full DIS vector '+tag,flush=True);return result
            start=time.monotonic();print('Compute full DIS vector '+tag,flush=True)
            if gradient:
                val,grad=valuegrad[label](par);grad=jax.tree_util.tree_map(float,grad)
                assert all(np.isfinite(v) for c in grad.values() for v in c.values())
            else:val=fns[label](par);grad=None
            val=float(val);assert np.isfinite(val)
            x,y,w,valid=nodes[label](par);assert valid
            x,y,w=map(np.asarray,(x,y,w));active=w!=0;x,y,w=x[active],y[active],w[active]
            rows=[]
            for xx,yy in zip(x,y):
                row=list(base);row[5:7]=[float(xx),float(yy)];rows.append(row)
            native_rows=native('QPM',rows,changes)
            resolved=parameters(native_rows[0],'QPM');assert resolved==par,('Native consumer mismatch',tag)
            expected=float(np.dot(w,np.array([r['value'] for r in native_rows[1:]])))
            np.testing.assert_allclose(val,expected,rtol=5e-10,atol=1e-28)
            result=dict(request=request,value=val,native=expected,gradient=grad,native_rows=len(w),seconds=time.monotonic()-start)
            atomic_json(checkpoint,result);archive_completed(out)
            print(f'Full DIS {tag}: {expected:.14g}, {len(w)} native nodes, {result["seconds"]:.1f}s',flush=True)
            return result

        coarse=compute('coarse',p,overrides,'nominal-coarse',True)
        fine=compute('fine',p,overrides,'nominal-fine',True)
        dv=abs(coarse['value']-fine['value'])/abs(fine['value'])
        dg=max(abs(coarse['gradient'][c][k]-fine['gradient'][c][k])*max(abs(v),.1)/abs(fine['value']) for c in p for k,v in p[c].items())
        atomic_json(out/'refinement.json',dict(value=dv,gradient=dg,value_gate=identity['value_gate'],gradient_gate=identity['gradient_gate']))
        assert dv<identity['value_gate'] and dg<identity['gradient_gate'],('Refinement',dv,dg)
    checks=[]
    columns=[(c,k) for c in sorted(p) for k in sorted(p[c])]
    if args.columns:
        selected=set(args.columns);assert selected<=set(c+':'+k for c,k in columns)
        columns=[(c,k) for c,k in columns if c+':'+k in selected]
    for consumer,key in columns:
        with Slot():
            assert processing=={str(p.relative_to(ROOT)):sha(p) for p in processing_paths},'Source drift'
            origin=p[consumer][key];prefix={'xsec':'top','structure':'sf','pdf':'pdf','charm':'charm'}[consumer]
            for frac in (2e-4,5e-5):
                step=frac*max(abs(origin),.1);pair=[]
                for sign in (-1,1):
                    par={c:dict(v) for c,v in p.items()};par[consumer][key]=origin+sign*step
                    changes={**overrides,prefix+':'+key:par[consumer][key]}
                    tag=f'fd-{consumer}-{key}-{frac}-{sign}'
                    pair.append(compute('fine',par,changes,tag))
                fd=(pair[1]['native']-pair[0]['native'])/(2*step)
                error=abs(fd-fine['gradient'][consumer][key])*max(abs(origin),.1)/abs(fine['value'])
                record=dict(consumer=consumer,key=key,step=step,native_fd=fd,gradient=fine['gradient'][consumer][key],scaled_error=error)
                checks.append(record);atomic_json(out/'progress.json',checks)
                assert np.isfinite(error) and error<identity['native_fd_gate'],record
            print('Full DIS native XML integral passed '+consumer+':'+key,flush=True)
    atomic_json(out/'summary.json',dict(passed=True,identity=identity_hash,current=args.current,
        value=fine['value'],refinement_value=dv,refinement_gradient=dg,checks=checks,
        source=processing,full_represented_xml=len(columns)==sum(map(len,p.values())),
        scope='One explicit C12/proton E10 profile of the fresh-total density integrated over full support; distinct from unqualified native adaptive Integral'))


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(15):print('Full DIS qualification waiting/running; native vectors and rules checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:main()
    finally:stop.set()
