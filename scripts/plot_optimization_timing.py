#!/usr/bin/env python3
"""Compare saved optimization histories; never evaluates physics."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--baseline',type=Path,required=True);ap.add_argument('--runs',type=Path,required=True)
ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
cases=[('Previous L-BFGS',a.baseline,'#9b7055','--'),
       ('Fused direct L-BFGS',a.runs/'direct-fused','#ca8a04','-.'),
       ('Prepared RES L-BFGS',a.runs/'fit','#176b8c','-'),
       ('Prepared RES Gauss-Newton',a.runs/'gauss-newton','#428561','-'),
       ('Direct Gauss-Newton (2 steps)',a.runs/'direct-gauss-newton','#7445a4',':')]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12,5.4),layout='constrained');labels=[];reference=None
for label,path,color,style in cases:
 h=json.loads((path/'history.json').read_text());s=json.loads((path/'summary.json').read_text())
 with np.load(path/'predictions.npz') as f:data=f['data'];prediction=f['final']
 if reference is not None and not np.array_equal(reference,data):raise ValueError('Different datasets')
 reference=data
 q=json.loads((path/'fit-quality.json').read_text())['global']
 chi=np.sum(((prediction.sum(axis=1)-data['xsec_nb_sr_GeV'])/data['error_random_nb_sr_GeV'])**2)
 if not np.isclose(chi,q['chi2'],rtol=1e-10):raise ValueError('Stale quality receipt')
 steps=np.array([r['step'] for r in h]);times=np.cumsum([r['seconds'] for r in h]);loss=[r['chi2_per_point'] for r in h]
 for ax,x in zip(axes,(steps,times)):
  ax.plot(x,loss,style,color=color,lw=1.8,label=label,marker='o' if len(h)==3 else None,ms=4)
  ax.grid(alpha=.2);ax.set_ylabel(r'$\chi^2/N$ (random errors)')
 labels.append(label+rf': $\chi^2/\nu={q["chi2_per_effective_dof"]:.3f}$')
axes[0].set_xlabel('Accepted step');axes[1].set_xlabel('Cumulative accepted-step work [s]')
axes[0].text(.98,.96,'\n'.join(labels),transform=axes[0].transAxes,ha='right',va='top',fontsize=8,
             bbox=dict(boxstyle='round,pad=.4',facecolor='white',edgecolor='#bbbbbb',alpha=.95))
axes[1].axhline(4.08,color='#888888',lw=.8,ls=':',label=r'Common target: $\chi^2/N\leq4.08$')
axes[1].legend(loc='upper right',fontsize=8)
fig.suptitle('G21 C12: same 250 points and 36 live controls, local CPU float64\n'
             'Setup/refinement excluded; prepared RES adds 490 s once per fixed dataset',fontsize=11)
fig.savefig(a.out/'optimization-comparison.pdf');fig.savefig(a.out/'optimization-comparison.png',dpi=180)
