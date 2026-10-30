#!/usr/bin/env python3
"""Render the saved fit; no physics recalculation or GENIE dependency."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
h=json.loads((a.run/'history.json').read_text());s=json.loads((a.run/'summary.json').read_text())
with np.load(a.run/'predictions.npz') as z:data=z['data'];initial=z['initial'];final=z['final']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
ax.plot([x['step'] for x in h],[x['chi2_per_point'] for x in h],color='#176b8c',lw=2)
ax.scatter([0,h[-1]['step']],[h[0]['chi2_per_point'],h[-1]['chi2_per_point']],color='#176b8c',zorder=3)
ax.set(xlabel='Accepted gradient-descent step',ylabel=r'$\chi^2/N$ (random errors)',title='G21 C12: 250 points, eight active fit controls')
ax.grid(alpha=.2);ax.text(.98,.96,f'{h[0]["chi2_per_point"]:.3f} → {h[-1]["chi2_per_point"]:.3f}\n{s["fit_wall_seconds_including_refinement"]:.2f} s incl. refinement; preparation separate',transform=ax.transAxes,ha='right',va='top')
fig.savefig(a.out/'chi2-history.png',dpi=180);fig.savefig(a.out/'chi2-history.pdf');plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
colors=['#2c7bb6','#a76cb1','#df8b20','#439c6d']
for ax,e in zip(axes.flat,np.unique(data['E_GeV'])):
 mask=data['E_GeV']==e;x=data['omega_GeV'][mask]
 ax.errorbar(x,data['xsec_nb_sr_GeV'][mask]/1000,yerr=data['error_random_nb_sr_GeV'][mask]/1000,fmt='.',ms=3,color='#333333',lw=.7,label='Sealock: random errors')
 ax.plot(x,initial[mask].sum(axis=1)/1000,'--',color='#777777',lw=1.5,label='Nominal G21')
 ax.plot(x,final[mask].sum(axis=1)/1000,color='#172c44',lw=2,label=f'After {h[-1]["step"]} steps')
 for j,name in enumerate(['QE','MEC','RES','DIS']):ax.plot(x,final[mask,j]/1000,lw=1,color=colors[j],label=name)
 ax.set(xlabel=r'$\omega$ [GeV]',ylabel=r'$d^2\sigma/(d\Omega\,dE^\prime)$ [$\mu$b/(sr GeV)]',title=f'E = {e:.3f} GeV, θ = 37.5°',ylim=(0,None));ax.grid(alpha=.15)
axes[0,0].legend(fontsize=8,ncol=2)
fig.suptitle('Differentiable point-prediction trial; no priors or correlated-error model',fontsize=12)
fig.savefig(a.out/'four-spectra.png',dpi=180);fig.savefig(a.out/'four-spectra.pdf');plt.close(fig)
fig,axes=plt.subplots(2,4,figsize=(12,5),layout='constrained')
names=['DIS scale','NRB scale','RES scale','RES Mv [GeV]','RES Omega','Wcut [GeV]','QE scale','MEC scale']
for i,ax in enumerate(axes.flat):
 ax.plot([r['step'] for r in h],[r['theta'][i] for r in h],lw=1.5,color='#176b8c')
 ax.set(title=names[i],xlabel='Step');ax.grid(alpha=.15)
 if i==5:ax.axhline(s['cut_floor'],color='#b63d3d',ls=':',label='Prepared-domain floor');ax.legend(fontsize=7)
fig.savefig(a.out/'parameter-history.png',dpi=180);fig.savefig(a.out/'parameter-history.pdf')
