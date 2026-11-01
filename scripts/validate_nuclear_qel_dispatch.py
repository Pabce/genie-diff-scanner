#!/usr/bin/env python3
"""Check native cutoff and held-state behavior without qualifying adaptive rates."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
from validate_nuclear_histogram_quadrature import slot,save
ROOT=Path(__file__).resolve().parents[1];AUDIT=ROOT/'audit/full-port-execution-2026-10-31'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args();out=args.output.resolve()
    build_path=ROOT/'out/reference/nuclear-qel-dispatch-build.json';build=read(build_path);binary=ROOT/'out/reference/nuclear_qel_dispatch';assert sha(binary)==build['binary_sha256']
    files={str(ROOT/p):v for p,v in build['sources'].items()};files[str(Path(__file__))]=sha(__file__);files[str(build_path)]=sha(build_path)
    prior_path=AUDIT/'nuclear-qel-local/qualification-v1/identity.json';prior=read(prior_path);files[str(prior_path)]=sha(prior_path)
    for group in ('native_sources','xml','pdg'):files.update(prior[group])
    # The branch and child sampler sources are part of this specific proof.
    for relative in ('src/Physics/QuasiElastic/XSection/NewQELXSec.cxx','src/Physics/NuclearState/LocalFGM.cxx','src/Physics/NuclearState/LocalFGM.h','src/Physics/NuclearState/NuclearModelMap.cxx','src/Physics/NuclearState/NuclearModelMap.h'):
        p=Path('/Users/pbarham/opt/genie-dev')/relative;files[str(p)]=sha(p)
    assert all(sha(p)==v for p,v in files.items())
    identity={'files':files,'scope':'Four direct LS/Dipole C12 native state/dispatch cases; no adaptive-rate acceptance','seed':1729,'cutoff':10.,'throws':1}
    if out.exists():assert args.resume and read(out/'identity.json')==identity
    else:out.mkdir(parents=True);save(out/'identity.json',identity)
    output=out/'native.jsonl';receipt=out/'native.receipt.json';command=[str(binary),str(output)]
    with slot('Native NewQEL strict-cutoff and held-state observation, four cases'):
        assert all(sha(p)==v for p,v in files.items())
        if receipt.exists():
            data=read(receipt);assert data['command']==command and data['output_sha256']==sha(output)
            assert all(sha(p)==v for p,v in data['images'].items())
        else:
            assert not output.exists(),'Preserve unreceipted output'
            start=time.monotonic()
            with (out/'native.log').open('w') as log:code=subprocess.run(command,env=dict(os.environ,GENIE='/Users/pbarham/opt/genie-dev'),stdout=log,stderr=subprocess.STDOUT).returncode
            assert code==0,'Inspect preserved output/log'
            rows=[json.loads(line) for line in output.read_text().splitlines()]
            save(receipt,{'command':command,'output_sha256':sha(output),'seconds':time.monotonic()-start,'images':{p:sha(p) for p in rows[0]['loaded_images'] if Path(p).is_file()}})
    rows=[json.loads(line) for line in output.read_text().splitlines()];meta,rows=rows[0],rows[1:];assert len(rows)==4
    assert meta['resolved_removal_offset']==.0317 and meta['selected_child']=='genie::LocalFGM'
    model=meta['model_registry'];assert float(model['IntegralNuclearInfluenceCutoffEnergy']['value'])==10.
    assert model['IntegralNucleonBindingMode']['value']=='UseNuclearModel'
    expected_energies=[np.nextafter(10.,0.),10.,np.nextafter(10.,np.inf),12.]
    for i,row in enumerate(rows):
        assert row['case']==i and row['energy']==expected_energies[i] and row['cutoff']==10.
        assert row['average']==(i<3) and row['seed']==1729
        assert int(row['integrator_registry']['NumNucleonThrows']['value'])==1
        assert (str(row['integrator_registry']['AverageOverNucleons']['value']).lower() in ('true','1'))==(i<3)
    for row in rows[:2]:
        assert row['model_momentum']==row['child_latent_momentum'] and np.linalg.norm(row['model_momentum'])>0
        assert row['model_removal']==row['child_removal']
    special=rows[2]
    assert special['model_momentum']==[0.,0.,0.] and np.linalg.norm(special['child_latent_momentum'])>0
    assert special['model_removal']==special['child_removal'] and special['model_removal']!=.041
    np.testing.assert_allclose(special['model_removal'],special['radius_zero_removal_from_latent'],rtol=0,atol=4e-16)
    held=rows[3];assert held['model_momentum']==[.1,0.,.15] and held['model_removal']==.041
    assert held['child_latent_momentum']==[.03,0.,.04] and held['child_removal']==.023
    summary={'passed':True,'scope':identity['scope'],'strict_cutoff_verified':True,'retained_correlated_removal_verified':True,'average_false_preserves_held_state_verified':True,
      'native_adaptive_rate_acceptance':False,'deterministic_expectation_acceptance':False,
      'cases':[{k:v for k,v in row.items() if k!='integrator_registry'} for row in rows],
      'files':{str(p):sha(p) for p in (out/'identity.json',output,receipt,out/'native.log')}}
    save(out/'summary.json',summary);print({k:v for k,v in summary.items() if k not in ('files','cases')},flush=True)

if __name__=='__main__':main()
