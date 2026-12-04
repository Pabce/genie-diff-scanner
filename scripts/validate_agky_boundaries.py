#!/usr/bin/env python3
"""Native and JIT rounding at AGKY multiplicity and suppression boundaries."""
import argparse,fcntl,threading
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.core import Current
from genie_diff_scanner.models import agky_kno as agky
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve()
    sources=[ROOT/'reference/agky_kno.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/agky_kno-build-command.json',ROOT/'scripts/direct_native_campaign.py']
    sources += [GENIE/'src'/p for p in ('Physics/Hadronization/AGKYLowW2019.cxx','Physics/Hadronization/AGKYLowW2019.h','Framework/Conventions/Constants.h')]
    native=DirectCampaign(out,ROOT/'out/reference/agky_kno',sources,genie=GENIE,native_profile='AGKY_boundary_rounding; ordinary_factory; cap_invariant_domain')
    first=native('AGKY',[[2212,14,1,1.55,0,1,0]])
    p={k:float(first[0]['registry'][k]['value']) for k in agky.KEYS};c=agky.Constants(**first[0]['constants'])
    thresholds=[c.neutron_mass+n*c.pion_mass for n in range(1,10)]
    thresholds += [(c.proton_mass+c.neutron_mass)/2+c.pion_mass,p['Wcut']]
    ws=[float(v) for w in thresholds for v in (np.nextafter(w,-np.inf),w,np.nextafter(w,np.inf))]
    rows=[];groups=[]
    for current in range(3):
        for hit in (2212,2112):
            for probe in ((11,-11) if current==0 else (14,-14)):
                groups.append((len(rows),current,hit,probe));rows += [[hit,probe,current,w,0,1,0] for w in ws]
    raw=native('AGKY',rows);expected=np.asarray([r['values'] for r in raw[1:]],dtype=float)
    eager=[];compiled=[]
    for start,current,hit,probe in groups:
        fn=jax.vmap(lambda w:agky.multiplicity_histogram(p,w,probe_pdg=probe,hit_pdg=hit,current=(Current.EM,Current.CC,Current.NC)[current],constants=c).values)
        eager.extend(np.asarray(fn(jnp.asarray(ws))));compiled.extend(np.asarray(jax.jit(fn)(jnp.asarray(ws))))
    eager=np.asarray(eager);compiled=np.asarray(compiled)
    mismatches=[]
    for index,(row,n,e,j) in enumerate(zip(rows,expected,eager,compiled)):
        if not (np.allclose(e,n,rtol=3e-12,atol=3e-15) and np.allclose(j,n,rtol=3e-12,atol=3e-15)):
            mismatches.append(dict(index=index,row=row,native=n.tolist(),eager=e.tolist(),jit=j.tolist(),native_bins=raw[index+1]['bins']))
    atomic_json(out/'summary.json',dict(passed=not mismatches,rows=rows,mismatches=mismatches,native_identity=native.identity_hash,
        sources={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'src/genie_diff_scanner/models/agky_kno.py')},
        scope='Exact and adjacent float boundaries through cap-invariant nmax<=10'))
    print(f'AGKY boundary fixtures {len(rows)}; mismatches {len(mismatches)}',flush=True)
    assert not mismatches, f'Boundary mismatch retained in {out}'


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('AGKY boundary check waiting/running; native calls checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('AGKY boundaries waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
    finally:stop.set()
