#!/usr/bin/env python3
"""Bounded, atomic/checkpointed native conditional-nuclear-measure validation."""
import argparse, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
import xml.etree.ElementTree as ET
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_general as n
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path);args=ap.parse_args()
    if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset ambient native overrides')
    genie=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'));binary=ROOT/'out/reference/nuclear_general'
    sources=[ROOT/'src/genie_diff_scanner/models/nuclear_general.py',ROOT/'reference/nuclear_general.cxx',Path(__file__),ROOT/'uv.lock']
    native=list((genie/'config').rglob('*.xml'))+list((genie/'lib').glob('*.dylib'))
    native+=list((genie/'src/Physics/NuclearState').glob('*.*'))+[genie/'data/evgen/catalogues/pdg/genie_pdg_table.txt']
    identity={'genie_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=genie,text=True).strip(),'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in sources},'native_hashes':{str(p):sha(p) for p in native if p.is_file()},'binary_sha256':sha(binary),'build':json.loads((ROOT/'out/reference/nuclear-general-build-command.json').read_text()),'tune':'G21_11a_00_000','jax':jax.__version__,'x64':True,'units':{'momentum':'GeV','radius':'fm','density':'fm^-3','probabilities':'dimensionless bin masses'},'scope':'conditional histograms, not radius-integrated cross sections','fermi_table_override_profile':'G21 SuSA','gates':{'bin_mass_abs':1e-13,'scalar_relative':1e-12,'native_fd_abs':2e-8}}
    if identity['genie_commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':ap.error('Unexpected GENIE commit')
    runtime=json.loads((ROOT/'audit/full-port-execution-2026-10-31/nuclear/runtime-libraries.json').read_text())
    if runtime['binary_sha256']!=identity['binary_sha256'] or any(sha(path)!=digest for path,digest in runtime['libraries'].items()):ap.error('Previously observed native runtime changed')
    identity['verified_runtime_images']=runtime['libraries']
    out=args.output.resolve()
    if out.exists():
        if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Use fresh output or identity-matching --resume')
    else:out.mkdir(parents=True);write(out/'identity.json',identity)
    seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
    if seed:
        previous=json.loads((seed/'identity.json').read_text())
        for key in ('native_hashes','binary_sha256','build','tune'):
            if previous[key]!=identity[key]:ap.error('Native reuse identity mismatch: '+key)
    started=time.monotonic();native_count=0;max_bin=0.;max_scalar=0.;max_removal=0.;receipts=[]
    def run(label,c):
        nonlocal native_count,max_bin,max_scalar,max_removal
        data=out/(label+'.json');receipt=out/(label+'.receipt.json');log=out/(label+'.log')
        if seed and not receipt.exists() and (seed/receipt.name).exists():
            previous=json.loads((seed/receipt.name).read_text())
            if previous['case']!=c or previous['sha256']!=sha(seed/data.name):raise RuntimeError('Native reuse input/output mismatch: '+label)
            shutil.copyfile(seed/data.name,data);shutil.copyfile(seed/log.name,log)
            write(receipt,dict(previous,reused_from=str(seed)))
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            if saved['case']!=c or saved['sha256']!=sha(data):raise RuntimeError('Checkpoint identity mismatch: '+label)
        else:
            if data.exists():raise RuntimeError('Unreceipted native output preserved: '+str(data))
            override={'LFG-MomentumCutOff' if c['mode']=='local' else 'RFG-MomentumCutOff':c['cutoff'],f"RFG-NucRemovalE@Pdg={1000000000+10000*c['z']+10*c['a']}":c['removal']}
            if c['mode']=='local':override.update({'SRC-Fraction':c['src'],'LFG-MomentumDependentErmv':c['momdep'],'LFG-ForcePositiveErmv':c['positive'],'LFG-UseMBDistForNegativeErmv':False})
            else:override['RFG-UseParametrization']=c.get('useparam',False)
            env=dict(os.environ,GENIE=str(genie))
            if 'kf_override' in c:
                overlay=out/(label+'-xml');overlay.mkdir(exist_ok=True)
                xml=ET.parse(genie/'config/FermiMomentumTables.xml');pdg=str(1000000000+10000*c['z']+10*c['a'])
                entry=xml.find(f"./kf_table[@name='SuSA']/kf[@nucleus_pdgc='{pdg}']")
                entry.find('n' if c['neutron'] else 'p').text=str(c['kf_override'])
                xml.write(overlay/'FermiMomentumTables.xml');env['GXMLPATH']=str(overlay)
            cmd=[str(binary),c['mode'],str(c['a']),str(c['z']),str(int(c['neutron'])),str(c['r']),str(data),str(c['pmax'])]+[k+'='+('true' if v is True else 'false' if v is False else format(v,'.17g')) for k,v in override.items()]
            t=time.monotonic()
            with log.open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
            write(receipt,{'case':c,'command':cmd,'sha256':sha(data),'seconds':time.monotonic()-t,'xml_overlay':env.get('GXMLPATH')})
        native_count+=1;r=json.loads(data.read_text());tgt=n.Target(c['a'],c['z'],c['neutron'])
        if c['mode']=='local':
            kf=n.local_fermi_momentum(c['r'],tgt,hbarc=r['hbarc']);p=n.LocalParameters(c['pmax'],c['cutoff'],c['src']);h=n.local_histogram(p,kf,n.HistogramSpec.at(p.pmax))
        else:
            table=n.load_fermi_table(genie/'config/FermiMomentumTables.xml',r['fermi_table']);kf=c.get('kf_override',n.parameterized_fermi_momentum(tgt) if c.get('useparam',False) and c['a']>=6 else n.table_fermi_momentum(table,tgt)[0]);p=n.BRParameters(c['pmax'],c['cutoff']);h=n.br_histogram(p,kf,n.HistogramSpec.at(p.pmax))
        scalars=[(float(kf),r['kf']),(float(n.density(c['r'],tgt)),r['density']),(n.binding_energy_per_nucleon(tgt),r['binding_formula']),(n.parameterized_binding_energy(tgt),r['binding_parameterized']),(n.parameterized_fermi_momentum(tgt)/(2*tgt.count/tgt.a)**(1/3),r['fermi_isoscalar_parameterized'])]
        se=max(abs(a-b)/max(abs(b),1e-15) for a,b in scalars)
        be=float(np.max(np.abs(np.asarray(h.masses)-r['probabilities'])))
        eb=n.parameterized_binding_energy(tgt) if c['mode']=='br' and c.get('useparam',False) and c['a']>=6 else c['removal']
        er=max(abs(b-float(n.local_removal_energy(a,kf,r['nucleon_mass'],eb,momentum_dependent=c['momdep'] and c['mode']=='local'))) for a,b in r['samples'])
        max_bin=max(max_bin,be);max_scalar=max(max_scalar,se);max_removal=max(max_removal,er)
        if not h.valid or be>1e-13 or se>1e-12 or er>1e-13:raise AssertionError((label,be,se,er))
        if abs(sum(r['probabilities'])-1)>1e-12:raise AssertionError('Native histogram is not normalized')
        receipts.append({'label':label,'max_bin_mass_error':be,'max_scalar_relative_error':se,'max_sample_removal_error':er})
        print(f"native case {native_count}: {label}; bin={be:.2g}, scalar={se:.2g}, removal={er:.2g}",flush=True)
        return r
    def case(mode='local',a=12,z=6,neutron=False,r=1.3,pmax=None,**kw):
        return dict(mode=mode,a=a,z=z,neutron=neutron,r=r,pmax=pmax or (1.0005 if mode=='local' else 4.0005),cutoff=.70037 if mode=='local' else .65037,src=.2,removal=.0317,momdep=False,positive=False,**kw)
    for a,z in [(4,2),(12,6),(16,8),(40,18),(56,26),(208,82)]:
        for neutron in (False,True):
            for mode in ('local','br'):
                c=case(mode,a,z,neutron,r=1.3 if a<20 else 3.)
                run(f'{mode}-{a}-{int(neutron)}',c)
    for i,changes in enumerate([{'src':0.},{'src':.12,'momdep':True,'positive':True},{'src':.2,'momdep':True},{'pmax':1.0},{'r':0.},{'r':6.}]):
        c=case();c.update(changes);run(f'local-branch-{i}',c)
    c=case('br',40,18,True);c['useparam']=True;run('br-parameterized',c)
    core_cases=[]
    for label,mode,changes in [
        ('local-core-only','local',{'pmax':.2005,'cutoff':.15}),
        ('local-no-src-tail','local',{'cutoff':.15}),
        ('br-core-only','br',{'pmax':.2005,'cutoff':.15}),
        ('br-kf-equals-max','br',{'pmax':.2005,'cutoff':.15,'kf_override':.2005}),
        ('br-final-fill-rounded-below-max','br',{'pmax':.1005,'cutoff':.09}),
        ('local-final-fill-rounded-below-max','local',{'pmax':.1005,'cutoff':.09}),
    ]:
        c=case(mode);c.update(changes);r=run(label,c);spec=n.HistogramSpec.at(c['pmax'])
        model=n.local_histogram if mode=='local' else n.br_histogram
        p=n.LocalParameters(c['pmax'],c['cutoff'],c['src']) if mode=='local' else n.BRParameters(c['pmax'],c['cutoff'])
        compiled=jax.jit(lambda pp,k:model(pp,k,spec).masses)(p,r['kf'])
        compiled_error=float(np.max(np.abs(np.asarray(compiled)-r['probabilities'])))
        if compiled_error>1e-13:raise AssertionError(('compiled core-only',label,compiled_error))
        core_cases.append({'label':label,'native_last_bin_mass':r['probabilities'][-1],'compiled_max_bin_error':compiled_error,'pmax_gradient':'unqualified_final_fill_rounding' if r['kf']>=c['pmax'] else 'regular_fixed_topology'})
    derivatives=[]
    for mode in ('local','br'):
        base=case(mode);r=run(mode+'-derivative-base',base);spec=n.HistogramSpec.at(base['pmax'])
        names=['pmax','cutoff']+(['src'] if mode=='local' else ['kf_override'])
        for name in names:
            value=r['kf'] if name=='kf_override' else base[name]
            def evaluated(v):
                kw=dict(base);kw[name]=v
                if mode=='local':h=n.local_histogram(n.LocalParameters(kw['pmax'],kw['cutoff'],kw['src']),r['kf'],spec)
                else:h=n.br_histogram(n.BRParameters(kw['pmax'],kw['cutoff']),kw.get('kf_override',r['kf']),spec)
                return jnp.concatenate([h.masses,jnp.array([n.momentum_moment(h,2)])])
            ad=np.asarray(jax.jacfwd(evaluated)(value))
            for step in (1e-6,3e-7):
                vals=[]
                for sign in (-1,1):
                    c=dict(base);c[name]=value+sign*step;rr=run(f'{mode}-fd-{name}-{step}-{sign}',c)
                    masses=np.asarray(rr['probabilities']);edges=np.linspace(0,c['pmax'],len(masses)+1)
                    moment=float(np.sum(masses*(edges[1:]**3-edges[:-1]**3)/(3*np.diff(edges))))
                    vals.append(np.r_[masses,moment])
                error=float(np.max(np.abs((vals[1]-vals[0])/(2*step)-ad)))
                if error>2e-8:raise AssertionError((mode,name,step,error))
                derivatives.append({'mode':mode,'parameter':name,'step':step,'max_abs_error':error})
    removal_derivatives=[]
    # The tail-free core has zero SRC/kF dependence after normalization. Its
    # endpoint-carrying pmax coordinate is deliberately not promoted by AD.
    core_derivatives=[]
    for mode,name in [('local','src'),('br','kf_override')]:
        base=case(mode);base.update(pmax=.2005,cutoff=.15)
        value=base['src'] if name=='src' else .228
        spec=n.HistogramSpec.at(base['pmax'])
        f=(lambda v:n.local_histogram(n.LocalParameters(base['pmax'],base['cutoff'],v),.2600265256263232,spec).masses) if mode=='local' else (lambda v:n.br_histogram(n.BRParameters(base['pmax'],base['cutoff']),v,spec).masses)
        ad=np.asarray(jax.jacfwd(f)(value))
        for step in (1e-6,3e-7):
            vals=[]
            for sign in (-1,1):
                c=dict(base);c[name]=value+sign*step;r=run(f'{mode}-core-fd-{name}-{step}-{sign}',c);vals.append(np.asarray(r['probabilities']))
            error=float(np.max(np.abs((vals[1]-vals[0])/(2*step)-ad)))
            if error>2e-8:raise AssertionError(('core-only derivative',mode,name,error))
            core_derivatives.append({'mode':mode,'parameter':name,'step':step,'max_abs_error':error,'activity':'inactive after native core normalization'})
    base=case();base['momdep']=True
    for step in (1e-6,3e-7):
        pair=[]
        for sign in (-1,1):
            c=dict(base);c['removal']+=sign*step
            pair.append(run(f'local-fd-removal-{step}-{sign}',c))
        pminus=np.asarray(pair[0]['samples']);pplus=np.asarray(pair[1]['samples'])
        if not np.array_equal(pminus[:,0],pplus[:,0]):raise AssertionError('Unexpected removal-dependent momentum sampling in unrejected branch')
        fd=(pplus[:,1]-pminus[:,1])/(2*step);error=float(np.max(np.abs(fd-1)))
        if error>2e-8:raise AssertionError(('removal',step,error))
        removal_derivatives.append({'parameter':'RFG-NucRemovalE@Pdg=1000060120','step':step,'max_abs_error':error})
    summary={'passed':True,'native_cases':native_count,'max_bin_mass_error':max_bin,'max_scalar_relative_error':max_scalar,'max_sample_removal_error':max_removal,'derivatives':derivatives,'removal_derivatives':removal_derivatives,'native_checks':receipts,'elapsed_seconds':time.monotonic()-started,'qualification':'conditional LocalFGM (SRC on/off) and BR momentum measures at sampled targets/radii; density/binding services; deterministic removal samples; XML histograms smooth only within topology cells','not_qualified':['radius-integrated measure','full nuclear-fold predictions','MB replacement','SpectralFunc','SpectralFunc1d','EffectiveSF','NuclearModelMap','full tune closure']}
    summary.update(core_only_checks=core_cases,core_only_derivatives=core_derivatives,endpoint_pmax_derivatives='unqualified when the final native fill can carry mass; float rounding changes membership inside fixed bin-count cells')
    write(out/'summary.json',summary);print(json.dumps({k:summary[k] for k in ('passed','native_cases','max_bin_mass_error','elapsed_seconds')}),flush=True)
if __name__=='__main__':main()
