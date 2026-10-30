#!/usr/bin/env python3
"""Select the four benchmark spectra from an external QES archive 12C.dat."""
import argparse,csv,hashlib,json
from pathlib import Path
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('source',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args()
rows=[]
for i,line in enumerate(a.source.read_text().splitlines(),1):
    fields=line.split()
    if len(fields)!=8 or fields[7]!='Sealock:1989nx':continue
    z,n,e,theta,omega,value,error=map(float,fields[:7])
    if (z,n)==(6.,12.) and theta==37.5 and e in (.961,1.108,1.299,1.501):rows.append([e,theta,omega,value,error,i])
if len(rows)!=250:raise ValueError(f'Expected 250 selected points; found {len(rows)}')
if a.output.exists():raise FileExistsError(a.output)
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('w',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['E_GeV','theta_deg','omega_GeV','xsec_nb_sr_GeV','error_random_nb_sr_GeV','source_row']);writer.writerows(rows)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt={'source':str(a.source.resolve()),'source_sha256':sha(a.source),'output_sha256':sha(a.output),'points':len(rows),
         'reference':'Sealock:1989nx','archive':'https://discovery.phys.virginia.edu/research/groups/qes-archive/data/12C.dat',
         'error_semantics':'tabulated random errors, not total experimental covariance','units':'nb/(sr GeV), per C12 nucleus'}
a.output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
