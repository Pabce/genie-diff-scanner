#!/usr/bin/env python3
"""Render the saved fit; no physics recalculation or GENIE dependency."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--quality',type=Path,help='Joint-fit dof receipt; defaults to RUN/fit-quality.json');a=ap.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
h=json.loads((a.run/'history.json').read_text());s=json.loads((a.run/'summary.json').read_text())
with np.load(a.run/'predictions.npz') as z:data=z['data'];initial=z['initial'];final=z['final']
quality_path=a.quality or a.run/'fit-quality.json'
if not quality_path.exists():raise FileNotFoundError('Create fit-quality diagnostics with scripts/export_fit_quality.py; do not guess panel dof')
quality=json.loads(quality_path.read_text())
for e in np.unique(data['E_GeV']):
 mask=data['E_GeV']==e;q=quality['spectra'][str(float(e))]
 observed_chi2=float(np.sum(((final[mask].sum(axis=1)-data['xsec_nb_sr_GeV'][mask])/data['error_random_nb_sr_GeV'][mask])**2))
 if q['points']!=int(mask.sum()) or not np.isclose(q['chi2'],observed_chi2,rtol=1e-10,atol=1e-10):raise ValueError('Fit-quality receipt does not match plotted predictions')
global_quality=quality['global']
global_ratio=global_quality['chi2_per_effective_dof']
global_label=(rf'Joint $\chi^2/\nu={global_ratio:.3f}$ ($\nu={global_quality["effective_dof"]:.0f}$)' if global_ratio is not None else 'Joint chi2/dof undefined')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
ax.plot([x['step'] for x in h],[x['chi2_per_point'] for x in h],color='#176b8c',lw=2)
ax.scatter([0,h[-1]['step']],[h[0]['chi2_per_point'],h[-1]['chi2_per_point']],color='#176b8c',zorder=3)
ax.set(xlabel='Accepted gradient-descent step',ylabel=r'$\chi^2/N$ (random errors)',title='G21 C12: 250 points, eight active fit controls')
ax.grid(alpha=.2);ax.text(.98,.96,f'{h[0]["chi2_per_point"]:.3f} → {h[-1]["chi2_per_point"]:.3f}\n'+global_label+f'\n{s["fit_wall_seconds_including_refinement"]:.2f} s incl. refinement; preparation separate',transform=ax.transAxes,ha='right',va='top',bbox=dict(boxstyle='round,pad=.35',facecolor='white',edgecolor='#bbbbbb',alpha=.95))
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
 q=quality['spectra'][str(float(e))];ratio=q['chi2_per_effective_dof']
 label=(rf'$\chi^2/\nu_{{\rm eff}}={ratio:.3f}$' if ratio is not None else r'$\chi^2/\nu_{\rm eff}$ undefined')
 label+= '\n'+rf'$\chi^2={q["chi2"]:.1f},\quad\nu_{{\rm eff}}={q["effective_dof"]:.2f}$'
 ax.set_ylim(0,ax.get_ylim()[1]*1.16)
 ax.text(.98,.97,label,transform=ax.transAxes,ha='right',va='top',fontsize=8.5,bbox=dict(boxstyle='round,pad=.35',facecolor='white',edgecolor='#aaaaaa',alpha=.95))
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=7,fontsize=8)
fig.suptitle(global_label+f' | {h[-1]["step"]}-step diagnostic\nLocal-linear dof allocation across shared parameters; random errors',fontsize=11)
fig.savefig(a.out/'four-spectra.png',dpi=180);fig.savefig(a.out/'four-spectra.pdf');plt.close(fig)
fig,axes=plt.subplots(2,4,figsize=(12,5),layout='constrained')
names=['DIS scale','NRB scale','RES scale','RES Mv [GeV]','RES Omega','Wcut [GeV]','QE scale','MEC scale']
for i,ax in enumerate(axes.flat):
 ax.plot([r['step'] for r in h],[r['theta'][i] for r in h],lw=1.5,color='#176b8c')
 ax.set(title=names[i],xlabel='Step');ax.grid(alpha=.15)
 if i==5:ax.axhline(s['cut_floor'],color='#b63d3d',ls=':',label='Prepared-domain floor');ax.legend(fontsize=7)
fig.suptitle(global_label,fontsize=11)
fig.savefig(a.out/'parameter-history.png',dpi=180);fig.savefig(a.out/'parameter-history.pdf')
