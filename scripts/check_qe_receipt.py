#!/usr/bin/env python3
"""Apply scale-aware acceptance checks to a saved QE validation summary."""
import argparse
import json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('summary',type=Path);args=p.parse_args()
s=json.loads(args.summary.read_text())
for b in s['bins']:
    ref=np.asarray(b['native_order12']);a,z=b['refinement'][-2:]
    atol=max(1e-13,1e-10*max(abs(ref)))
    np.testing.assert_allclose(z['value'],ref,rtol=2e-5,atol=atol)
    np.testing.assert_allclose(z['value'],a['value'],rtol=2e-5,atol=atol)
    # Inactive-cut derivatives cancel to roundoff after moving cell subdivisions.
    for key in z['jacobian']:
        coarse=np.asarray(a['jacobian'][key]);fine=np.asarray(z['jacobian'][key])
        np.testing.assert_allclose(fine,coarse,rtol=2e-4,atol=max(1e-9,1e-9*max(abs(fine))))
    print(b['name']+': scale-aware value and gradient checks passed')
