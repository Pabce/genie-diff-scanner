#!/usr/bin/env python3
"""Qualify the total-only H3 profile against source-locked native calls."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.core.contracts import Target
from genie_diff_scanner.models.anomaly_gamma import total

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=[ROOT/'reference/anomaly_gamma.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/anomaly_gamma-build-command.json']
    sources += [p for p in (GENIE/'src/Physics/AnomalyMediatedNuGamma').rglob('*') if p.suffix in ('.cxx','.h')]
    sources += [GENIE/'src'/p for p in ('Framework/Conventions/Constants.h','Framework/Conventions/Units.h',
        'Framework/Interaction/Target.cxx','Framework/Interaction/InitialState.cxx','Framework/Interaction/Interaction.cxx',
        'Framework/Algorithm/Algorithm.cxx','Framework/Algorithm/AlgConfigPool.cxx','Framework/Utils/XmlParserUtils.cxx',
        'Framework/Utils/TuneId.cxx','Framework/ParticleData/PDGLibrary.cxx')]
    sources += [GENIE/'config'/name for name in ('H3AMNuGammaPXSec.xml','master_config.xml','ModelConfiguration.xml')]
    native=DirectCampaign(out,ROOT/'out/reference/anomaly_gamma',sources,genie=GENIE)
    cutoff=(.938272081+.939565413)/4
    energies=[0.,.001,.02,.2,cutoff-1e-9,cutoff,cutoff+1e-9,.5]
    rows=[];specs=[]
    for a,z in ((1,1),(1,0),(12,6),(40,18),(208,82)):
        target=1000000000+z*10000+a*10
        for hit,count in ((2212,z),(2112,a-z)):
            if count==0:continue
            for probe in (12,-12,14,-14,16,-16):
                for assume in (0,1):
                    for e in energies:
                        rows.append([target,hit,probe,e,assume]);specs.append((Target(target,a,z),hit,probe,bool(assume)))
    base=native('H3',rows);meta=base[0]
    assert set(meta['registry'])=={'AMNuGamma-Gw'}
    gw=meta['registry']['AMNuGamma-Gw']['value']
    # One traced batch per fixed species/profile avoids replicating scalar graphs.
    def predict(value):
        p={'AMNuGamma-Gw':value};parts=[]
        for offset in range(0,len(rows),len(energies)):
            target,hit,probe,assume=specs[offset]
            parts.append(total(p,jnp.asarray(energies),target=target,hit_pdg=hit,probe_pdg=probe,
                assume_free_nucleon=assume,mean_nucleon_mass=meta['mean_nucleon_mass'],cm2_in_gev_minus2=meta['cm2_in_gev_minus2']))
        return jnp.concatenate(parts)
    fn=jax.jit(predict);actual=np.asarray(fn(float(gw)));ref=np.array([r['total'] for r in base[1:]])
    np.testing.assert_allclose(actual,ref,rtol=8e-14,atol=1e-40)
    assert all(r['differential_placeholder']==1 for r in base[1:])
    ad=np.asarray(jax.jit(jax.jacfwd(predict))(float(gw)));checks=[]
    for step in (.002,.0006):
        pair=[]
        for sign in (-1,1):
            raw=native('H3',rows,{'AMNuGamma-Gw':gw+sign*step})
            vals=np.array([r['total'] for r in raw[1:]]);pair.append(vals)
            np.testing.assert_allclose(fn(gw+sign*step),vals,rtol=8e-14,atol=1e-40)
        fd=(pair[1]-pair[0])/(2*step);err=float(np.max(abs(fd-ad)/np.maximum(abs(ref),1e-30)))
        assert err<1e-7;checks.append(dict(step=step,max_error_over_nominal=err))
    special=[]
    for value in (0.,-4.,7.):
        raw=native('H3',rows,{'AMNuGamma-Gw':value})
        np.testing.assert_allclose(fn(value),[r['total'] for r in raw[1:]],rtol=8e-14,atol=1e-40)
        special.append(value)
    fn(float(gw)).block_until_ready();times=[]
    for _ in range(20):
        start=time.perf_counter();fn(float(gw)).block_until_ready();times.append(time.perf_counter()-start)
    summary=dict(state='passed',algorithm='genie::H3AMNuGammaPXSec/Default',observable='total_only',
        points=len(rows),energy_frame='hit_nucleon_rest; native fixtures have stationary hits',active_XML_parameters=['AMNuGamma-Gw'],xml_checks=checks,coupling_samples=[gw,*special],
        energies_GeV=energies,targets=[[a,z] for a,z in ((1,1),(1,0),(12,6),(40,18),(208,82))],
        probes=[12,-12,14,-14,16,-16],cm2_in_gev_minus2=meta['cm2_in_gev_minus2'],
        mean_nucleon_mass=meta['mean_nucleon_mass'],max_relative_difference=float(np.max(abs(actual-ref)/np.maximum(abs(ref),1e-30))),
        native_differential='constant_one_placeholder; no differential port',identity_hash=native.identity_hash,
        warm_batch_median_s=float(np.median(times)),batch_size=len(rows),
        full_P17_complete=False,full_tune_complete=False,
        caveats=['Per-hit-species totals carry Z or N; a nuclear total requires summing the allowed species.',
                 'Only native multiplicity is included; no nuclear motion/binding model is applied.',
                 'No two-sided energy derivative at the upper hard cutoff; differential distribution absent.'])
    atomic_json(out/'fixtures.json',dict(meta=meta,rows=rows,native=ref.tolist()))
    atomic_json(out/'summary.json',summary)
    atomic_json(out/'processing-identity.json',{str(p.relative_to(ROOT)):sha(p) for p in
        [Path(__file__),ROOT/'scripts/direct_native_campaign.py',ROOT/'src/genie_diff_scanner/models/anomaly_gamma.py']})
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    print('Waiting for H3 native validation compute slot',flush=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);main()
