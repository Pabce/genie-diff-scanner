#!/usr/bin/env python3
"""Render saved, matched performance trials; never recompute physics."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--runs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
ap.add_argument('--baseline-label',default='Previous direct DIS, 6 workers')
ap.add_argument('--candidate-label',default='Fused x-outer DIS, 6 workers')
ap.add_argument('--identical-quadrature',action='store_true')
a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
read=lambda p:json.loads((a.runs/p).read_text())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
cases=[(a.baseline_label,'baseline-fit','#805d46','--'),
       (a.candidate_label,'optimized-fit','#247c79','-')]
fig,axes=plt.subplots(1,2,figsize=(12,5.1),layout='constrained');diagnostics=[]
reference=None
for label,name,color,style in cases:
    h=read(name+'/history.json');q=read(name+'/fit-quality.json')['global']
    with np.load(a.runs/name/'predictions.npz') as f:
        data=f['data'];v=f['final']
    if reference is not None and not np.array_equal(reference,data):raise ValueError('Data mismatch')
    reference=data
    chi=np.sum(((v.sum(1)-data['xsec_nb_sr_GeV'])/data['error_random_nb_sr_GeV'])**2)
    if not np.isclose(chi,q['chi2'],rtol=1e-11):raise ValueError('Stale quality receipt')
    for ax,x in zip(axes,([r['step'] for r in h],np.cumsum([r['seconds'] for r in h]))):
        ax.plot(x,[250*r['chi2_per_point'] for r in h],ls=style,color=color,lw=2,
                marker='o' if name=='optimized-fit' else 's',ms=4,fillstyle='none',label=label)
    diagnostics.append(label+': '+rf'$\chi^2/\nu={q["chi2"]:.2f}/{q["effective_dof"]:.0f}={q["chi2_per_effective_dof"]:.3f}$')
for ax in axes:
    ax.set_ylabel(r'$\chi^2$ (released random errors)');ax.grid(alpha=.18)
    ax.text(.98,.97,'Final conditional local diagnostics\n'+'\n'.join(diagnostics),
            transform=ax.transAxes,ha='right',va='top',fontsize=7.7,
            bbox=dict(boxstyle='round,pad=.4',facecolor='white',edgecolor='#bbbbbb'))
    ax.margins(y=.3)
axes[0].set_xlabel('Recorded step (step 1 re-solves the three amplitudes)')
axes[1].set_xlabel('Cumulative descent work [s], including rejected trials')
axes[1].legend(loc='lower left',fontsize=8)
quadrature_note='identical quadrature' if a.identical_quadrature else 'independently checked quadrature'
fig.suptitle('Matched Gauss-Newton continuation: same 250 points, all 36 XML controls\nSame starting vector, reset controller and GENIE constraints; '+quadrature_note,fontsize=11)
fig.supxlabel('Local-linear dof conditional on active constraints; all three profiled amplitudes included.\nCompilation, initial/periodic refinement and independent validation are separate from descent work.',fontsize=9)
for suffix in ('pdf','png'):fig.savefig(a.out/('optimizer-comparison.'+suffix),dpi=180)
plt.close(fig)

names=['baseline-full','candidate-full']
labels=[a.baseline_label.replace(', ','\n',1),a.candidate_label.replace(', ','\n',1)]
reports=[read(n+'/summary.json') for n in names]
if not all(r['passed'] and r['points']==250 and r['columns']==36 for r in reports):raise ValueError('Invalid benchmark')
medians=[r['median_seconds'] for r in reports]
fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
ax.bar(labels,medians,color=['#805d46','#247c79'],width=.58)
for k,(r,m) in enumerate(zip(reports,medians)):
    t=[x['seconds'] for x in r['calls']];ax.scatter([k]*len(t),t,color='#222222',s=18,zorder=3)
    ax.text(k,max(t)+.1,f'{m:.2f} s\n{medians[0]/m:.2f}x',ha='center',va='bottom')
# The timing vector is the OLD endpoint, not the final short-fit vector.
old=read('benchmark-fit-quality.json')['global']
if not np.isclose(old['chi2'],250*reports[0]['calls'][0]['parity']['reference_loss'],rtol=1e-12):
    raise ValueError('Timing-vector fit quality does not match the evaluated vector')
ax.text(.98,.98,rf'Fixed vector: $\chi^2/\nu={old["chi2"]:.2f}/{old["effective_dof"]:.0f}={old["chi2_per_effective_dof"]:.3f}$',
        transform=ax.transAxes,ha='right',va='top',fontsize=8,
        bbox=dict(boxstyle='round,pad=.3',facecolor='white',edgecolor='#bbbbbb'))
ax.set(ylim=(0,max(medians)*1.34),ylabel='Seconds per fresh value + all-36-column evaluation',
       title='Identical parameter vector; local float64 CPU, '+quadrature_note)
ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig.supxlabel('Medians of three fresh repetitions per case; dots show individual calls.\nIncludes topology, tensors, host work and checkpoint I/O; compilation and warm-up excluded.',fontsize=9)
for suffix in ('pdf','png'):fig.savefig(a.out/('fresh-evaluation-timing.'+suffix),dpi=180)
