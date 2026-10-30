#!/usr/bin/env python3
"""Render round-two saved fit histories and fresh-evaluation timing receipts."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--runs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
cases=[('Original direct / fixed GN','baseline-fixed','#7b6654','--'),('New direct / fixed GN','direct-fixed-scalar','#327ca2','-'),('New direct / adaptive GN','adaptive','#d18b26','-'),('New direct / profiled GN','profiled-refined','#29835d','-')]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(13,5.6),layout='constrained');labels=[];reference=None
for label,name,color,style in cases:
 path=a.runs/name;h=json.loads((path/'history.json').read_text());s=json.loads((path/'summary.json').read_text());q=json.loads((path/'fit-quality.json').read_text())['global']
 with np.load(path/'predictions.npz') as f:data=f['data'];v=f['final']
 if reference is not None and not np.array_equal(reference,data):raise ValueError('Different data')
 reference=data
 chi=float(np.sum(((v.sum(1)-data['xsec_nb_sr_GeV'])/data['error_random_nb_sr_GeV'])**2))
 if not np.isclose(chi,q['chi2'],rtol=1e-10):raise ValueError('Stale quality receipt')
 for ax,x in zip(axes,([r['step'] for r in h],np.cumsum([r['seconds'] for r in h]))):
  ax.plot(x,[r['chi2_per_point'] for r in h],style,color=color,lw=1.9,marker='o',ms=3,label=label)
 labels.append(f'{label}: '+rf'$\chi^2/\nu={q["chi2"]:.1f}/{q["effective_dof"]:.0f}={q["chi2_per_effective_dof"]:.3f}$')
for ax in axes:
 ax.set_ylabel(r'$\chi^2/N$ (random errors)');ax.grid(alpha=.18)
 ax.text(.98,.97,'Final diagnostics\n'+'\n'.join(labels),transform=ax.transAxes,ha='right',va='top',fontsize=7.7,bbox=dict(boxstyle='round,pad=.4',facecolor='white',edgecolor='#bbbbbb',alpha=.96))
 ax.axhline(2.8,color='#aaaaaa',lw=.8,ls=':')
axes[0].set_xlabel('Accepted step (profiled run: step 1 solves three scales)')
axes[1].set_xlabel('Cumulative descent work [s], including rejected trials')
axes[1].legend(loc='center right',fontsize=8)
fig.suptitle('G21 C12: 250 points, all 36 XML controls fitted, local float64 CPU\nProfiled run uses tighter DIS quadrature; setup and independent refinement separate',fontsize=11)
fig.savefig(a.out/'optimizer-comparison.pdf');fig.savefig(a.out/'optimizer-comparison.png',dpi=180);plt.close(fig)
bench=json.loads((a.runs/'full-timing-refined/summary.json').read_text())
if not bench['passed']:raise ValueError('Failed timing qualification')
names=['old-direct-batch1','res-w-batch1','res-w-batch4'];labels=['Original direct','W-outer RES\nscalar DIS','W-outer RES\nbatched DIS']
medians=[bench['modes'][n]['median_seconds'] for n in names]
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');ax.bar(labels,medians,color=['#7b6654','#327ca2','#29835d'],width=.58)
for i,(n,median) in enumerate(zip(names,medians)):
 times=bench['modes'][n]['seconds'];ax.scatter([i]*len(times),times,color='#222222',s=16,zorder=3)
 ax.text(i,max(times)+.13,f'{median:.3f} s\n{medians[0]/median:.2f}×',ha='center',va='bottom')
ax.set(ylim=(0,max(medians)*1.35),ylabel='Seconds per fresh value + all-36-gradient evaluation',title='Same 250 points and parameter vector; three workers')
ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
# This is a timing comparison at the fixed-run endpoint; include its quality.
q=json.loads((a.runs/'profiled-refined/fit-quality.json').read_text())['global']
ax.text(.98,.97,rf'Benchmark vector: $\chi^2/\nu={q["chi2"]:.1f}/{q["effective_dof"]:.0f}={q["chi2_per_effective_dof"]:.3f}$',transform=ax.transAxes,ha='right',va='top',fontsize=8,bbox=dict(boxstyle='round,pad=.3',facecolor='white',edgecolor='#bbbbbb'))
fig.supxlabel('Medians of three interleaved repetitions; dots show individual timings.\nIncludes tensors, shared physics, topology and checkpoint I/O; compilation excluded.',fontsize=9)
fig.savefig(a.out/'fresh-evaluation-timing.pdf');fig.savefig(a.out/'fresh-evaluation-timing.png',dpi=180)
