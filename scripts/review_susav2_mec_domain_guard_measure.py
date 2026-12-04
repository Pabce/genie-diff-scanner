#!/usr/bin/env python3
"""Independent 1D guard-area check using saved rectangle/support and weights."""
from pathlib import Path
import math
from scipy.integrate import quad
from scipy.optimize import brentq
from susav2_mec_domain_common import ROOT,BASE,read,sha
from genie_diff_scanner.inventory.native import atomic_json

out=BASE/'guard-measure-v1';out.mkdir(parents=True,exist_ok=True);reports=[];files={str(Path(__file__).resolve()):sha(Path(__file__).resolve())}
for name in ('inclusive',):
    fixture_path=BASE/'pure-v2'/'inputs.json';fixture=read(fixture_path)
    asset=Path(fixture['asset']['path']);assert sha(asset)==fixture['asset']['sha256']
    with asset.open() as stream:
        stream.readline();dimensions=stream.readline().split();axes=stream.readline().split()
    assert dimensions[2]=='MEC_EM' and int(axes[3])==0
    q3_lower=float(axes[4]);q3_upper=q3_lower+(int(dimensions[4])-1)*float(axes[5])
    assert (q3_lower,q3_upper)==(.005,2.)
    files[str(fixture_path)]=sha(fixture_path);files[str(asset)]=sha(asset)
    for order in (2,3,4):
        folder=BASE/('native-gauss3-v1' if order==3 else 'native-v1')/f'{name}-nominal-{order}'
        preflight=folder/'preflight.json';plan=read(preflight)[1];files[str(preflight)]=sha(preflight)
        e=plan['guard_energy'];mass=plan['final_mass'];cut=plan['applied_q2_cut'];cosine=plan['cosine_lower'];lower=plan['q0_lower'];upper=plan['q0_upper']
        def signed_width(q0):
            k=math.sqrt(max(0.,(e-q0)**2-mass**2))
            lo=max(q3_lower,abs(e-k),math.sqrt(q0*q0+cut))
            hi=min(q3_upper,math.sqrt(max(0.,e*e+k*k-2*e*k*cosine)))
            return hi-lo
        # A scalar root and an independent adaptive 1D rule replace all native
        # tensor-cell partitions. Only this bounded full rectangle is checked.
        assert cosine==-1 and lower<upper and signed_width(lower)>0 and signed_width(upper)<0
        crossing=brentq(signed_width,lower,upper,xtol=5e-15,rtol=1e-14)
        value,error=quad(lambda q0:max(0.,signed_width(q0)),lower,upper,points=[crossing],epsabs=1e-12,epsrel=1e-12,limit=200)
        records=[]
        for p in sorted(folder.glob('chunk-[0-9][0-9][0-9].json')):
            r=read(p);assert r['passed'];records.append(r);files[str(p)]=sha(p)
        observed=math.fsum(r['guard_measure'] for r in records);relative=abs(value-observed)/value
        assert math.isfinite(error) and error<1e-11 and relative<3e-6
        reports.append(dict(passed=True,name=name,order=order,guard_q0_lower=lower,guard_q0_upper=upper,guard_q3_support=[q3_lower,q3_upper],outgoing_cosine_lower=cosine,applied_q2_cut=cut,physical_end_crossing=crossing,independent_1d_measure=value,independent_estimated_error=error,saved_sum_weights=observed,relative_error=relative,native_density_calls=0))
        print('Saved full-domain guard measure',reports[-1],flush=True)
atomic_json(out/'result.json',dict(passed=True,scope='Independent scalar 1D area of saved guard-domain projection, inclusive MEC and native orders2/3/4; no density agreement or native/JAX replay used.',gate=3e-6,profiles=reports,max_relative_error=max(r['relative_error'] for r in reports),files=files))
